# Data

## `shots.csv`

One row per shot, built from **StatsBomb Open Data** by `download_data.py`.

| | |
|---|---|
| Rows | 17,094 shots (16,545 after excluding penalties) |
| Matches | 658 |
| Competitions | 12 competition-seasons |
| Goal rate | 11.6% |
| Size | ~5.4 MB |

### Competitions included

| Competition | Matches | Shots |
|---|---|---|
| FIFA World Cup 2018 | 64 | 1,706 |
| FIFA World Cup 2022 | 64 | 1,494 |
| UEFA Euro 2020 | 51 | 1,289 |
| UEFA Euro 2024 | 51 | 1,340 |
| Women's World Cup 2019 | 52 | 1,314 |
| Women's World Cup 2023 | 64 | 1,678 |
| Copa America 2024 | 32 | 790 |
| UEFA Women's Euro 2022 | 31 | 881 |
| UEFA Women's Euro 2025 | 31 | 913 |
| African Cup of Nations 2023 | 52 | 1,244 |
| 1. Bundesliga 2023/24 | 34 | 916 |
| FA Women's Super League 2023/24 | 132 | 3,529 |

Men's and women's football are both represented, which matters: a model trained only
on elite men's tournaments tends to be over-confident on the women's game.

### Rebuilding it

```bash
python download_data.py            # ~2 minutes, downloads 658 matches
python download_data.py --force    # ignore the resume checkpoints
```

The script streams each match's event JSON, keeps only the shots, and discards the
rest — about 1.5 GB of raw JSON becomes a 5 MB CSV. Finished matches are checkpointed
so an interrupted run resumes rather than restarting.

### Columns

| Group | Columns |
|---|---|
| Identifiers | `match_id`, `competition`, `season`, `team`, `player_id`, `player` |
| Context | `period`, `minute`, `second`, `play_pattern`, `shot_type` |
| Shot description | `body_part`, `technique`, `under_pressure`, `first_time`, `one_on_one`, `aerial_won`, `open_goal`, `deflected` |
| Raw geometry | `x`, `y`, `end_x`, `end_y`, `end_z` |
| Engineered geometry | `distance`, `angle`, `distance_to_goalkeeper` |
| Preceding action | `prev_event_type`, `prev_is_cross`, `prev_is_through_ball`, `prev_is_cutback` |
| 360 freeze frame | `has_freeze_frame`, `defenders_in_cone`, `nearest_defender_dist`, `mean_defender_cone_dist`, `n_defenders_in_box`, `n_attackers_in_box`, `gk_distance_from_goal_line`, `gk_offset_from_centre` |
| Benchmark | `statsbomb_xg` |
| Target | `is_goal` |

`statsbomb_xg` is **never used as a feature** — it is StatsBomb's own published estimate,
kept so this project can be compared against a commercial model on identical shots.

## Coordinate system

StatsBomb uses a 120 x 80 yard pitch with the shooting team always attacking towards
`x = 120`. The goal mouth spans `y = 36` to `y = 44`.

```
(0,80) --------------------------------- (120,80)
  |                                          |
  |                  [goal] y=36..44         |
(0,0)  --------------------------------- (120,0)
```

## Licence and attribution

Data (c) **StatsBomb**, used under the StatsBomb Open Data user agreement:
free for research, education and non-commercial analysis, **attribution required**.
https://github.com/statsbomb/open-data

This repository redistributes a derived shot table, not the underlying event data.
If you reuse it, credit StatsBomb.

Entity names in this dataset are football teams and players; no personal data beyond
public match records is included.
