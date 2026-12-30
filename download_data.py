"""Download StatsBomb Open Data and build the shot-level xG dataset.

Usage
-----
    python download_data.py                 # build data/shots.csv (skips finished work)
    python download_data.py --force         # rebuild from scratch
    python download_data.py --workers 12    # more parallel downloads

The script is deliberately re-runnable: every finished match is appended to
``data/_partial.csv`` and its id recorded in ``data/_completed_matches.txt``, so an
interrupted download resumes where it stopped instead of starting over.

StatsBomb Open Data: https://github.com/statsbomb/open-data
Licence: free for research/education, attribution to StatsBomb required, non-commercial.
Pitch coordinate system: 120 x 80 yards, the shooting team always attacks towards x = 120.
The goal mouth spans y = 36 to y = 44.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
EVENTS_URL = BASE + "/events/{match_id}.json"
MATCHES_URL = BASE + "/matches/{competition_id}/{season_id}.json"

DATA_DIR = Path(__file__).resolve().parent / "data"
PARTIAL_CSV = DATA_DIR / "_partial.csv"
DONE_FILE = DATA_DIR / "_completed_matches.txt"
OUTPUT_CSV = DATA_DIR / "shots.csv"

# Goal geometry (StatsBomb pitch: 120 x 80).
GOAL_X = 120.0
GOAL_Y_MIN, GOAL_Y_MAX = 36.0, 44.0
GOAL_HALF_WIDTH = (GOAL_Y_MAX - GOAL_Y_MIN) / 2  # 4 yards

# Competitions chosen to give a broad, modern sample: four World Cups/Euros across
# men's and women's football, plus two domestic leagues. Every competition below has
# 360 freeze-frame data, so defensive-context features are available for all matches.
COMPETITIONS: list[tuple[int, int, str]] = [
    (43, 3, "FIFA World Cup 2018"),
    (43, 106, "FIFA World Cup 2022"),
    (55, 43, "UEFA Euro 2020"),
    (55, 282, "UEFA Euro 2024"),
    (72, 30, "Women's World Cup 2019"),
    (72, 107, "Women's World Cup 2023"),
    (223, 282, "Copa America 2024"),
    (53, 106, "UEFA Women's Euro 2022"),
    (53, 315, "UEFA Women's Euro 2025"),
    (1267, 107, "African Cup of Nations 2023"),
    (9, 281, "1. Bundesliga 2023/24"),
    (37, 281, "FA Women's Super League 2023/24"),
]

FIELDS = [
    # identifiers / provenance
    "match_id", "competition", "season", "team", "player_id", "player",
    # context
    "period", "minute", "second", "play_pattern", "shot_type",
    # shot description
    "body_part", "technique", "under_pressure", "first_time", "one_on_one",
    "aerial_won", "open_goal", "deflected",
    # raw geometry
    "x", "y", "end_x", "end_y", "end_z",
    # engineered geometry
    "distance", "angle", "distance_to_goalkeeper",
    # preceding action
    "prev_event_type", "prev_is_cross", "prev_is_through_ball", "prev_is_cutback",
    # freeze-frame context (360 data)
    "has_freeze_frame", "defenders_in_cone", "nearest_defender_dist",
    "mean_defender_cone_dist", "n_defenders_in_box", "n_attackers_in_box",
    "gk_distance_from_goal_line", "gk_offset_from_centre",
    # benchmark (never used as a model feature)
    "statsbomb_xg",
    # target
    "is_goal",
]


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #
def fetch_json(url: str, retries: int = 4, timeout: int = 60) -> Any:
    """GET a JSON document with exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_error}")


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def shot_distance(x: float, y: float) -> float:
    """Euclidean distance from the shot location to the centre of the goal."""
    return math.hypot(GOAL_X - x, GOAL_Y_MIN + GOAL_HALF_WIDTH - y)


def shot_angle(x: float, y: float) -> float:
    """Angle (radians) subtended by the goal mouth as seen from the shot location.

    A shot from the penalty spot is worth roughly 0.35 rad; a shot from the
    halfway line is a few hundredths. This is the single strongest pre-shot
    predictor in any xG model.
    """
    if x >= GOAL_X:
        return 0.0
    left = math.hypot(GOAL_X - x, GOAL_Y_MAX - y)   # to the top post
    right = math.hypot(GOAL_X - x, GOAL_Y_MIN - y)  # to the bottom post
    mouth = GOAL_Y_MAX - GOAL_Y_MIN
    # Law of cosines, guarded against floating-point drift outside [-1, 1].
    cosine = (left**2 + right**2 - mouth**2) / (2 * left * right)
    return math.acos(max(-1.0, min(1.0, cosine)))


def point_in_triangle(p, a, b, c) -> bool:
    """Barycentric point-in-triangle test, used for the shooting cone."""
    d1 = (p[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[1] - b[1])
    d2 = (p[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (p[1] - c[1])
    d3 = (p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1])
    has_negative = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_positive = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_negative and has_positive)


def freeze_frame_features(shot: dict, x: float, y: float) -> dict[str, float | None]:
    """Summarise the 360 freeze frame around a shot.

    Returns ``None`` values when a match has no 360 data; the modelling pipeline
    imputes those and keeps a ``has_freeze_frame`` indicator.
    """
    frame = shot.get("freeze_frame")
    empty = {
        "has_freeze_frame": 0,
        "defenders_in_cone": None,
        "nearest_defender_dist": None,
        "mean_defender_cone_dist": None,
        "n_defenders_in_box": None,
        "n_attackers_in_box": None,
        "gk_distance_from_goal_line": None,
        "gk_offset_from_centre": None,
        "distance_to_goalkeeper": None,
    }
    if not frame:
        return empty

    shooter = (x, y)
    post_top = (GOAL_X, GOAL_Y_MAX)
    post_bottom = (GOAL_X, GOAL_Y_MIN)

    cone_distances: list[float] = []
    nearest = math.inf
    defenders_in_box = 0
    attackers_in_box = 0
    gk_distance = None
    gk_offset = None
    gk_to_shooter = None

    for entry in frame:
        position = entry.get("position", {}).get("name", "")
        teammate = entry.get("teammate", False)
        loc = entry.get("location") or [None, None]
        if loc[0] is None or loc[1] is None:
            continue
        px, py = float(loc[0]), float(loc[1])

        # Penalty area in StatsBomb coordinates: x 102-120, y 18-62.
        in_box = px >= 102.0 and 18.0 <= py <= 62.0
        if in_box:
            if teammate:
                attackers_in_box += 1
            else:
                defenders_in_box += 1

        if position == "Goalkeeper":
            gk_distance = 120.0 - px          # yards off the goal line
            gk_offset = abs(py - 40.0)        # yards off centre
            gk_to_shooter = math.hypot(px - x, py - y)
            continue

        if not teammate:
            dist = math.hypot(px - x, py - y)
            nearest = min(nearest, dist)
            if point_in_triangle((px, py), shooter, post_top, post_bottom):
                cone_distances.append(dist)

    return {
        "has_freeze_frame": 1,
        "defenders_in_cone": float(len(cone_distances)),
        "nearest_defender_dist": None if math.isinf(nearest) else nearest,
        "mean_defender_cone_dist": sum(cone_distances) / len(cone_distances)
        if cone_distances
        else None,
        "n_defenders_in_box": float(defenders_in_box),
        "n_attackers_in_box": float(attackers_in_box),
        "gk_distance_from_goal_line": gk_distance,
        "gk_offset_from_centre": gk_offset,
        "distance_to_goalkeeper": gk_to_shooter,
    }


# --------------------------------------------------------------------------- #
# Parsing one match
# --------------------------------------------------------------------------- #
def parse_match(events: list[dict], meta: dict) -> list[dict]:
    """Extract one row per shot from a match's event stream."""
    rows: list[dict] = []
    for index, event in enumerate(events):
        if event.get("type", {}).get("name") != "Shot":
            continue
        shot = event.get("shot", {})
        loc = event.get("location") or [None, None]
        if loc[0] is None or loc[1] is None:
            continue
        x, y = float(loc[0]), float(loc[1])

        end = shot.get("end_location") or [None, None, None]
        prev = events[index - 1] if index > 0 else {}
        prev_type = prev.get("type", {}).get("name")
        prev_pass = prev.get("pass", {}) or {}

        outcome = shot.get("outcome", {}).get("name")
        row = {
            "match_id": meta["match_id"],
            "competition": meta["competition"],
            "season": meta["season"],
            "team": event.get("team", {}).get("name"),
            "player_id": event.get("player", {}).get("id"),
            "player": event.get("player", {}).get("name"),
            "period": event.get("period"),
            "minute": event.get("minute"),
            "second": event.get("second"),
            "play_pattern": event.get("play_pattern", {}).get("name"),
            "shot_type": shot.get("type", {}).get("name"),
            "body_part": shot.get("body_part", {}).get("name"),
            "technique": shot.get("technique", {}).get("name"),
            "under_pressure": int(bool(event.get("under_pressure", False))),
            "first_time": int(bool(shot.get("first_time", False))),
            "one_on_one": int(bool(shot.get("one_on_one", False))),
            "aerial_won": int(bool(shot.get("aerial_won", False))),
            "open_goal": int(bool(shot.get("open_goal", False))),
            "deflected": int(bool(event.get("deflected", False))),
            "x": x,
            "y": y,
            "end_x": end[0] if len(end) > 0 else None,
            "end_y": end[1] if len(end) > 1 else None,
            "end_z": end[2] if len(end) > 2 else None,
            "distance": shot_distance(x, y),
            "angle": shot_angle(x, y),
            "prev_event_type": prev_type,
            "prev_is_cross": int(bool(prev_pass.get("cross", False))),
            "prev_is_through_ball": int(bool(prev_pass.get("through_ball", False))),
            "prev_is_cutback": int(bool(prev_pass.get("cut_back", False))),
            "statsbomb_xg": shot.get("statsbomb_xg"),
            "is_goal": int(outcome == "Goal"),
        }
        row.update(freeze_frame_features(shot, x, y))

        rows.append(row)
    return rows


def download_match(match: dict, comp_label: str, season: str) -> list[dict]:
    events = fetch_json(EVENTS_URL.format(match_id=match["match_id"]))
    meta = {
        "match_id": match["match_id"],
        "competition": comp_label,
        "season": season,
    }
    return parse_match(events, meta)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def load_completed() -> set[int]:
    if not DONE_FILE.exists():
        return set()
    return {int(line) for line in DONE_FILE.read_text().splitlines() if line.strip()}


def append_rows(rows: list[dict]) -> None:
    new_file = not PARTIAL_CSV.exists()
    with PARTIAL_CSV.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def build(workers: int, force: bool) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if force:
        for path in (PARTIAL_CSV, DONE_FILE, OUTPUT_CSV):
            path.unlink(missing_ok=True)

    completed = load_completed()

    tasks: list[tuple[dict, str, str]] = []
    for competition_id, season_id, label in COMPETITIONS:
        matches = fetch_json(MATCHES_URL.format(competition_id=competition_id, season_id=season_id))
        season = f"{competition_id}/{season_id}"
        print(f"  {label:<32} {len(matches):>4} matches", flush=True)
        tasks.extend((match, label, season) for match in matches)

    pending = [t for t in tasks if t[0]["match_id"] not in completed]
    print(f"\nTotal matches: {len(tasks)} | already done: {len(completed)} | to fetch: {len(pending)}\n", flush=True)

    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_match, match, label, season): match["match_id"]
            for match, label, season in pending
        }
        for done, future in enumerate(as_completed(futures), start=1):
            match_id = futures[future]
            try:
                rows = future.result()
            except Exception as exc:  # noqa: BLE001 - a single bad match must not stop the run
                print(f"  !! match {match_id} failed: {exc}", file=sys.stderr, flush=True)
                continue
            if rows:
                append_rows(rows)
            with DONE_FILE.open("a", encoding="utf-8") as handle:
                handle.write(f"{match_id}\n")
            if done % 25 == 0 or done == len(pending):
                elapsed = time.time() - started
                rate = done / elapsed if elapsed else 0
                eta = (len(pending) - done) / rate if rate else 0
                print(
                    f"  [{done:>4}/{len(pending)}] {rate:5.1f} matches/s | ETA {eta:5.0f}s",
                    flush=True,
                )

    # Consolidate, de-duplicate and sort.
    import pandas as pd

    frame = pd.read_csv(PARTIAL_CSV)
    frame = frame.drop_duplicates(subset=["match_id", "player_id", "period", "minute", "second", "x", "y"])
    frame = frame.sort_values(["match_id", "period", "minute", "second"]).reset_index(drop=True)
    frame.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 62)
    print(f"shots      : {len(frame):,}")
    print(f"matches    : {frame['match_id'].nunique():,}")
    print(f"goal rate  : {frame['is_goal'].mean():.3%}")
    print(f"written to : {OUTPUT_CSV} ({OUTPUT_CSV.stat().st_size / 1e6:.2f} MB)")
    print("=" * 62)

    # The partial artefacts are no longer needed.
    PARTIAL_CSV.unlink(missing_ok=True)
    DONE_FILE.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads (default 8)")
    parser.add_argument("--force", action="store_true", help="ignore checkpoints and rebuild")
    args = parser.parse_args()

    if shutil.which("python") is None:  # pragma: no cover - defensive
        print("python not found on PATH", file=sys.stderr)

    print("StatsBomb Open Data -> shots.csv")
    print("Data (c) StatsBomb, used under the StatsBomb Open Data user agreement\n")
    build(workers=args.workers, force=args.force)


if __name__ == "__main__":
    main()
