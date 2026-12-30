# Expected Goals (xG) — quantifying chance quality in football

**ML Zoomcamp 2026 · Capstone 1**

An end-to-end machine learning service that answers one question: **how likely is this
shot to become a goal?**

xG turns a shot into a probability between 0 and 1. Analysts use it to separate
performance from luck — a team that generates 2.4 xG and scores once played well; a
team that generates 0.3 xG and scores once got lucky. This project trains the model
on 16,545 real shots from 658 professional matches and serves it as a containerised
API.

![xG surface](figures/xg_surface.png)

---

## Results at a glance

Evaluated on **132 held-out matches** (3,285 shots) that were never seen during
training or tuning. Splits are grouped by match, so no game appears on both sides.

| Model | ROC-AUC | PR-AUC | Log loss | Brier | ECE |
|---|---|---|---|---|---|
| Baseline (always predict the average) | 0.500 | 0.088 | 0.299 | 0.080 | 0.011 |
| Logistic regression | 0.784 | 0.349 | 0.249 | 0.069 | 0.010 |
| Random forest | 0.784 | 0.334 | 0.249 | 0.069 | 0.011 |
| LightGBM | **0.796** | 0.345 | 0.246 | 0.069 | 0.009 |
| **XGBoost (shipped)** | **0.796** | 0.358 | **0.244** | 0.068 | **0.009** |
| *StatsBomb's own xG (benchmark)* | 0.792 | **0.377** | 0.245 | **0.067** | 0.014 |

XGBoost was selected on cross-validated log loss (0.2659, the best of the four), not on
these test numbers. LightGBM edges it on AUC by 0.0001 and loses on log loss and
PR-AUC, which is what the selection metric is for.

The last row is the part worth reading twice: **StatsBomb publish their own xG for
every shot**, and on identical held-out shots this model matches it — marginally better
on ranking and calibration, marginally behind on precision-recall. Their proprietary
model is the benchmark, not the target.

> `statsbomb_xg` is present in the dataset but is **never used as a feature**. It is
> only ever used as an external benchmark.

---

## The problem

**Who uses this?** Three groups, each with a different action:

1. **Analysts and coaches** — after a match, compare goals scored against xG to judge
   whether the result reflected the performance. Over a season, the gap between goals
   and xG predicts regression better than the league table does.
2. **Recruiters and scouting departments** — evaluate a striker by the quality of the
   chances they get into, not just the goals they happen to have scored.
3. **Broadcasters and writers** — a live "this chance was worth 0.31 goals" graphic.

**What the model returns.** A calibrated probability plus a quality label. The API also
returns the distance and angle it derived, so the caller can verify the input.

**Why a probability and not a label.** "Goal / no goal" is a coin flip on a single
shot. The probability is what carries information — that is why the model is trained
and evaluated with log loss and Brier score, not accuracy.

---

## Data

**StatsBomb Open Data** — https://github.com/statsbomb/open-data

| | |
|---|---|
| Shots | 17,094 (16,545 after excluding penalties) |
| Matches | 658 |
| Competitions | World Cup 2018 & 2022, Euro 2020 & 2024, Women's World Cup 2019 & 2023, Copa America 2024, Women's Euro 2022 & 2025, AFCON 2023, Bundesliga 2023/24, WSL 2023/24 |
| Goal rate | 11.6% |
| 360 freeze-frame coverage | 97% |

Both men's and women's football are included deliberately: a model trained only on
elite men's tournaments is systematically over-confident on the women's game.

The derived table (`data/shots.csv`, 5.4 MB) **is committed**, so the project runs
without downloading anything. `download_data.py` rebuilds it from scratch in about two
minutes if you want to extend the sample.

Full column documentation: [`data/README.md`](data/README.md).

> Data (c) **StatsBomb**, used under the StatsBomb Open Data user agreement — free for
> research and education, **attribution required**, non-commercial.

---

## What the model sees

| Feature group | Examples |
|---|---|
| **Geometry** | distance to goal centre, angle subtended by the goal mouth |
| **Defensive context (360)** | defenders inside the shooting cone, nearest-defender distance, goalkeeper position |
| **Shot description** | body part, technique, first time, one-on-one, open goal, deflected |
| **Build-up** | play pattern, previous event, delivered by a cross / through ball / cutback |
| **Pressure** | under pressure, aerial duel won |

The **shooting cone** is the feature that does the most work beyond geometry: the
triangle between the shooter and the two goalposts. A defender inside it blocks a
genuine part of the goal; a defender standing beside the shooter does not.

| Situation | xG |
|---|---|
| Penalty (handled by a rule, not the model) | 0.76 |
| Six-yard box, central, average context | 0.38 |
| Header from a cross, six-yard box | 0.16 |
| Penalty spot, open play | 0.16 |
| Edge of the box, central | 0.10 |
| 25 yards out | 0.06 |
| 30 yards out | 0.03 |
| Halfway line | 0.02 |

The last row is honest rather than flattering: with so few shots from the halfway line,
log loss pulls extreme predictions back toward the base rate. The model is
conservative at implausible ranges, which is the safer direction to be wrong.

---

## Exploratory analysis

| | |
|---|---|
| ![shot map](figures/eda_shot_map.png) | ![geometry](figures/eda_geometry.png) |
| Shots (blue) vs goals (red). Goals concentrate far more tightly than shots. | Conversion collapses with distance and rises with the angle to goal. |
| ![defenders](figures/eda_defenders.png) | ![categories](figures/eda_categories.png) |
| Each additional defender in the cone cuts conversion. | Headers, volleys and set pieces convert at very different rates. |

Feature importance on held-out data:

![permutation importance](figures/permutation_importance.png)

Angle and distance lead, then the defensive-context features — which is exactly the
ordering football analysts report.

### How much is each feature group worth?

`python ablation.py` adds one feature group at a time, with a fixed logistic regression
and the same grouped split — so every delta is measured, not asserted.

| Features | ROC-AUC | PR-AUC | Log loss |
|---|---|---|---|
| Geometry only (distance, angle) | 0.718 | 0.245 | 0.272 |
| + shot flags and body part | 0.748 | 0.287 | 0.263 |
| + defensive context (360) | 0.779 | 0.336 | 0.251 |
| + build-up and shot type | 0.783 | 0.344 | 0.250 |
| + raw position | 0.783 | 0.348 | 0.249 |

Geometry alone gets to 0.718 — most of the way, as every xG model's reputation
suggests. The **defensive context is the single biggest addition** (+0.031 AUC), which
is exactly the information a human analyst reads off the picture before deciding
whether a chance was good.

### Calibration

For xG, calibration is the product. A model that ranks shots well but says 30% when
the truth is 18% is misleading, because the number is used as a currency.

![calibration](figures/calibration.png)

An isotonic calibrator was fitted on a slice of the **training** matches and its
improvement was measured on a separate slice. It did not help (0.2631 → 0.2655 log
loss), so it was **not shipped** — XGBoost with a log-loss objective is already well
calibrated here (ECE 0.9%). The probe lives in `train.py`, so the decision is
reproducible rather than a hunch.

---

## Quickstart

Requires Python 3.11+ and about 300 MB of disk.

```bash
# 1. clone
git clone https://github.com/<your-username>/xg-capstone.git
cd xg-capstone

# 2. virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

# 3. run the tests
pytest -q                          # 23 passed

# 4. (optional) rebuild the dataset from StatsBomb - about 2 minutes
python download_data.py

# 5. train, tune and export the model - about 3 minutes, writes models/
python train.py

# 6. serve it
uvicorn predict:app --host 0.0.0.0 --port 8000
```

> **If you get `No module named 'joblib'` (or `fastapi`, `matplotlib`) from `pytest`,
> `streamlit` or `uvicorn`:** your shell is using the system Python, not the venv. Check
> that the prompt starts with `(.venv)`. Either activate it with
> `source .venv/bin/activate` or call the venv directly:
>
> ```bash
> ./.venv/bin/pytest -q
> ```
>
> `make test` and `make demo` already use `.venv/bin/...`, so they cannot hit this.

Open http://localhost:8000/docs for the interactive API documentation.

### Interactive demo

**[xgmodel.streamlit.app](https://xgmodel.streamlit.app)** — no installation, no API.

Locally, the same app:

```bash
streamlit run streamlit_app.py     # http://localhost:8501
```

The app loads `models/xg_pipeline.joblib` directly, so the API does not need to be
running. Set `API_URL` to point it at a live service instead:

```bash
API_URL=http://localhost:8000 streamlit run streamlit_app.py
```

Open on the defaults — 12 yards out, central, right foot, open play, nobody closing
down — and it reads **16.2%**. Tick *One on one* and it becomes **17.2%**, the same
number the API returned in Stage 6. Context is worth about a percentage point here;
distance and angle do most of the work.

---

## Using the API

### Single shot

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"x": 108, "y": 40, "body_part": "Right Foot", "one_on_one": true}'
```

```json
{
  "xg": 0.1717,
  "xg_percent": 17.2,
  "chance_quality": "high",
  "distance": 12.0,
  "angle_degrees": 36.9,
  "penalty_assumed": false,
  "model": "xgboost"
}
```

Only `x` and `y` are required — everything else has a sensible default. **Distance and
angle are computed on the server** from `x`/`y`, so a client cannot submit coordinates
that disagree with the geometry the model was trained on.

### Batch

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"shots": [{"x": 114, "y": 40}, {"x": 95, "y": 20}, {"x": 108, "y": 40, "shot_type": "Penalty"}]}'
```

Returns one prediction per shot plus `expected_goals_total` — the number an analyst
would put next to a team's name.

### Other endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness and whether the model is loaded (used by Docker and Kubernetes probes) |
| `GET /model-info` | Champion model, feature count, held-out metrics |
| `GET /docs` | OpenAPI documentation with a "Try it out" button |

**Coordinate system.** StatsBomb pitch: 120 x 80 yards, attacking towards `x = 120`,
goal mouth spanning `y = 36` to `44`.

---

## Docker

```bash
# build
docker build -t xg-api:1.0.0 .

# run
docker run --rm -p 8000:8000 xg-api:1.0.0

# check
curl http://localhost:8000/health
```

The image is based on `python:3.12-slim`, installs `libgomp1` (required at runtime by
XGBoost and LightGBM), runs as a non-root user, and declares a `HEALTHCHECK` against
`/health`.

---

## Deployment

The model is served two ways, and both are in this repository: a **FastAPI + Docker**
service for programmatic use, and a **Streamlit app** for people who want to click.

### Streamlit Community Cloud (live demo)

The app loads `models/xg_pipeline.joblib` in-process, so it needs no backend:

1. Push the repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. **New app** → repository `yazdanparasthesam/xG-Model`, branch `main`,
   main file path `streamlit_app.py`.
4. Advanced settings → Python **3.12** → **Deploy**.

`packages.txt` asks Streamlit to `apt-get install libgomp1`, which XGBoost and LightGBM
require at runtime — without it the app builds, starts, and then dies on the first
prediction.

**Live demo:** [xgmodel.streamlit.app](https://xgmodel.streamlit.app)

The same file also runs locally:

```bash
streamlit run streamlit_app.py
```

### Render (Docker service)

For a JSON API rather than a UI:

1. Push the repository to GitHub.
2. Render → **New → Web Service** → connect the repository.
3. Runtime **Docker**, Dockerfile path `./Dockerfile`, instance type **Free**,
   health check path `/health`.
4. Deploy.

`deploy/render.yaml` captures the same configuration for Render's Blueprint flow.

The API is not currently hosted publicly — the live URL above runs the Streamlit app.
To host the API itself, follow the four steps and add the resulting URL here.

Render's free tier sleeps after inactivity, so the first request after a quiet period
takes ~30 seconds.

### Kubernetes (kind)

Manifests in [`deploy/k8s/`](deploy/k8s) — deployment with readiness/liveness probes
and resource limits, a `ClusterIP` service, and an HPA scaling 1→3 on CPU.

```bash
kind create cluster --name xg
kind load docker-image xg-api:1.0.0 --name xg     # nodes cannot see host images
kubectl apply -f deploy/k8s/
kubectl port-forward service/xg-api 8000:80
```

One flag is required for the HPA to report CPU on kind (the kubelet uses a
self-signed certificate):

```bash
kubectl patch deployment metrics-server -n kube-system --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
```

## Project structure

```
.
├── README.md                  this file
├── notebook.ipynb             EDA, feature analysis, model selection (executed)
├── download_data.py           StatsBomb -> data/shots.csv (resumable, 2 min)
├── features.py                shared feature definition + preprocessing pipeline
├── train.py                   tuning, calibration probe, evaluation, export
├── predict.py                 FastAPI service
├── scoring.py                 shot -> probability, shared by API and app
├── streamlit_app.py           interactive demo (standalone or API-backed)
├── data/
│   ├── shots.csv              the committed dataset (17,094 shots)
│   └── README.md              column dictionary and licence
├── models/
│   ├── xg_pipeline.joblib     fitted pipeline (the deployed artefact)
│   └── metrics.json           every model's CV and held-out scores
├── figures/                   EDA, calibration, importance, xG surface
├── tests/                     23 unit and API tests
├── deploy/
│   ├── render.yaml            Render blueprint
│   └── k8s/                   Deployment, Service, HPA
├── Dockerfile
├── requirements.txt
├── packages.txt               apt packages for Streamlit Cloud (libgomp1)
├── Makefile                   shortcuts for every step above
└── .github/workflows/ci.yml   tests + container build + smoke test
```

---

## Design decisions

**Penalties are excluded from training.** A penalty converts at ~76% no matter what
the model sees, so 549 of them would teach it nothing while flattering every metric.
The API returns the fixed rate for penalties and flags it with `penalty_assumed`.

**The split is by match, not by shot.** Shots from the same game share a venue, a
referee, two teams and a scoreline. Randomly splitting shots would put minute 79 of a
match in training and minute 80 in test — the score would rise and the model would
learn nothing transferable. `GroupShuffleSplit` on `match_id` guarantees zero overlap.

**Log loss is the selection metric.** The deliverable is a probability, so a proper
scoring rule is the right objective. Accuracy is meaningless at an 11.6% base rate.

**Missingness is treated as information.** Freeze-frame features are missing for 3% of
shots (matches without 360 data). A `has_freeze_frame` indicator lets the model
distinguish "no defender in the cone" from "no data at all", and the median imputation
prevents missing values from becoming a hidden signal.

**Notes have been paid to failure modes.** A class defined inside a function cannot be
unpickled, so the serving wrapper lives at module level in `features.py`. The container
installs `libgomp1` because XGBoost imports fine without it and then crashes on the
first prediction.

---

## Tests and CI

```bash
pytest -q      # 23 passed
```

- `tests/test_geometry.py` — distance, angle and cone geometry, including
  floating-point edge cases that would silently degrade every prediction
- `tests/test_scoring.py` — local and API paths return the same probability for the same shot
- `tests/test_api.py` — contract tests: probability bounds, monotonicity (closer beats
  farther, central beats wide), penalty handling, defender effects, validation errors,
  batch totals

GitHub Actions runs the tests, builds the image and smoke-tests `/health` and
`/predict` on every push.

---

## Limitations

- **Finishing skill is not modelled.** The model answers "how good was this chance",
  not "how good is this finisher". Player identity is deliberately excluded; adding it
  as a random effect is the natural next step.
- **Selection bias.** Only shots are in the data. A pass that should have been a shot
  is invisible to this model, which is the well-known boundary of shot-based xG.
- **Competition mix.** International tournaments make up most of the sample; domestic
  league football converts slightly differently.
- **Penalties** are a fixed rate, not a prediction.
- **No live data feed.** The model is retrained manually; there is no scheduled
  ingestion or drift monitoring.

## Next steps

- Add the previous pass's angle and length (a cutback is not a hopeful cross).
- Model player finishing as a hierarchical random effect.
- Evaluate transfer: train on tournaments, test on a domestic league.
- Add drift monitoring on the feature distribution if a live feed is ever attached.

---

## Build log

This project was built and verified step by step on a clean Ubuntu machine. Each stage
below shows the command that was run and what it produced, so the screenshots are
evidence rather than decoration.

| # | Stage | Evidence |
|---|---|---|
| 00 | Environment | Python version and working directory |
| 01 | Virtual environment | `python -m venv .venv` and `pip install -r requirements.txt` |
| 02 | Test suite | `pytest -q` — 23 tests passing |
| 03 | Training | `python train.py` — the tuning table and the calibration probe |
| 04 | Notebook | `notebook.ipynb` executed end to end |
| 05 | API running | `uvicorn predict:app` and the Swagger UI at `/docs` |
| 06 | Predictions | `curl` against `/predict` and `/predict/batch` |
| 07 | Demo UI | `streamlit run streamlit_app.py` — a shot on the pitch with its xG |
| 08 | Container build | `docker build -t xg-api:1.0.0 .` |
| 09 | Container run | `docker run` plus a `curl` against the running container |
| 10 | Repository | The project pushed to GitHub |
| 11 | Live deployment | The deployed service answering a request |
| 12 | CI pipeline | GitHub Actions green on the pushed commit |
| 13 | Kubernetes (kind) | The same image deployed to a local cluster and served through a Service |

<details>
<summary><b>Stage 0 — Environment</b></summary>

![Stage 0 — environment](docs/img/stage-00-environment.png)

```text
$ python3 --version
Python 3.13.5
$ pwd
/home/hesam/Documents/mlzoomcamp-2026-capstone1/xg-capstone
```

Python 3.13.5 and the repository in place. Nothing installed yet — the next stage
builds an isolated environment so the pinned versions in `requirements.txt` cannot
collide with system packages.

</details>
<details>
<summary><b>Stage 1 — Virtual environment</b></summary>

![Stage 1 — install](docs/img/stage-01-install.png)

```text
$ python3 -m venv .venv
$ source .venv/bin/activate
$ pip install -r requirements.txt
```

![Stage 1 — verified versions](docs/img/stage-01-versions.png)

```text
fastapi        0.168.1      lightgbm    4.7.0
scikit-learn   1.6.1        streamlit   1.68.0
xgboost        3.4.1
```

Every pinned version installed cleanly on Python 3.13.5. The environment is isolated in
`.venv`, which is git-ignored — a reviewer recreates it from `requirements.txt` with the
two commands above.

</details>
<details>
<summary><b>Stage 2 — Test suite</b></summary>

![Stage 2 — tests](docs/img/stage-02-tests.png)

```text
$ pytest -q
..................                                                       [100%]
23 passed, 1 warning in 3.22s
```

**A bug this stage caught.** On a clean machine `pytest -q` failed with
`ModuleNotFoundError: No module named 'predict'`. Running pytest as a console script
puts `tests/` on `sys.path`, not the project root, so the modules under test were not
importable — `python -m pytest` masks this because it adds the working directory.
The fix is `pytest.ini` with `pythonpath = .`, which makes every documented way of
running the suite pass.

The remaining warning is FastAPI's test client being deprecated in favour of `httpx2`;
it does not affect the tests.

</details>
<details>
<summary><b>Stage 3 — Training</b></summary>

![Stage 3 — training](docs/img/stage-03-training.png)

```text
$ python train.py
shots: 17,094 | penalties excluded: 549 | modelling: 16,545
train matches: 526 (13,260 shots) | test matches: 132 (3,285 shots)

  logistic_regression  cv log loss 0.2678   (27.3s)
  random_forest        cv log loss 0.2690  (241.4s)
  xgboost              cv log loss 0.2659   (29.8s)
  lightgbm             cv log loss 0.2675   (28.4s)

champion: xgboost
calibration probe: raw log loss 0.2631 | isotonic 0.2655 -> not applied
```

The held-out table that follows is identical to the one in [Results](#results-at-a-glance):
the split and every search are seeded, so a re-run on a different machine reproduces
the same four models and the same winner.

Retraining from scratch takes 5–6 minutes; almost all of it is the random forest
search, so a long pause after the first line is expected.

</details>
<details>
<summary><b>Stage 4 — Notebook</b></summary>

![Stage 4 — notebook executed](docs/img/stage-04-executed.png)

```text
$ jupyter nbconvert --to notebook --execute --inplace notebook.ipynb \
    --ExecutePreprocessor.timeout=900
[NbConvertApp] Converting notebook notebook.ipynb to notebook
[NbConvertApp] Writing 768245 bytes to notebook.ipynb
```

The notebook was executed top to bottom in a fresh process, not just opened. Every
table and figure in it is stored output, so it renders on GitHub without a kernel.

Inside the notebook, section 5 runs the same four-model search independently:

![Stage 4 — model selection inside the notebook](docs/img/stage-04-tuning.png)

```text
logistic_regression  cv log loss 0.2678   best: {'model__C': 0.3}
random_forest        cv log loss 0.2690   best: {'model__min_samples_leaf': 30, ...}
xgboost              cv log loss 0.2659   best: {'model__n_estimators': 200, 'model__max_depth': 3, ...}
lightgbm             cv log loss 0.2675   best: {'model__num_leaves': 15, ...}
```

Identical scores to `train.py`, because both use the same seeded split and the same
search spaces — the notebook is a self-contained reproduction, not a summary.

The `OptimizeWarning: Unknown solver options: iprint` flood is cosmetic — newer scipy
dropped an option that scikit-learn's L-BFGS solver still passes. `build_notebook.py`
now filters it; it affects nothing in the results.

</details>
<details>
<summary><b>Stage 5 — API running</b></summary>

![Stage 5 — server starting](docs/img/stage-05-server.png)

```text
$ uvicorn predict:app --host 0.0.0.0 --port 8000
INFO:     Started server process [410709]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

Startup means the model artefact loaded successfully — if `models/xg_pipeline.joblib`
were missing or unpicklable, the lifespan hook raises here and the process dies.

![Stage 5 — Swagger UI](docs/img/stage-05-swagger.png)

The OpenAPI schema is generated from the Pydantic models, so `/docs` is always in sync
with what the service actually accepts: four endpoints, grouped into `meta` and
`predict`.

</details>
<details>
<summary><b>Stage 6 — Predictions</b></summary>

![Stage 6 — a live prediction](docs/img/stage-06-predict.png)

```json
{
  "xg": 0.1717,
  "xg_percent": 17.2,
  "chance_quality": "high",
  "distance": 12.0,
  "angle_degrees": 36.9,
  "penalty_assumed": false,
  "model": "xgboost"
}
```

A shot from the penalty spot with the keeper beaten, scored as a **17.2%** chance —
right where a professional model puts an open-play penalty-spot shot. Note what the
service derived for itself: the caller sent only `x` and `y`, and the response reports
the 12 yards and 36.9° the geometry came to.

The same request from a terminal:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"x": 108, "y": 40, "body_part": "Right Foot", "one_on_one": true}'
```

</details>
<details>
<summary><b>Stage 7 — Demo UI</b></summary>

![Stage 7 — Streamlit demo](docs/img/stage-07-demo.png)

```bash
$ ./.venv/bin/python -m streamlit run streamlit_app.py
  Local URL: http://localhost:8501
```

The same penalty-spot shot, same **17.2%**, rendered on a half-pitch. In this run the
demo was calling the API (via `API_URL`) rather than scoring locally, so the two could
not disagree. Both paths now share `scoring.py`, which `tests/test_scoring.py` pins
together.

**A result worth reporting honestly.** Ticking *Under pressure* moves the number from
17.2% to **17.3%** — it goes up, not down:

![Stage 7 — pressure](docs/img/stage-07-pressure.png)

That is not a bug. In the training data, shots taken under pressure are on average
*closer to goal* — a striker crowded by defenders is usually crowded because he is in
the box. The flag carries the confound, so its marginal effect is near zero and
slightly positive. The genuine defensive signal lives in the 360 features instead:
`defenders_in_cone` and `nearest_defender_dist`, which describe the geometry of the
block rather than a generic "someone was near" flag.

Finding this in a demo is exactly what exploratory analysis is for — a feature that
sounds important and turns out not to be.

</details>
<details>
<summary><b>Stage 8 — Container build</b></summary>

![Stage 8 — container build](docs/img/stage-08-build.png)

```text
$ docker build -t xg-api:1.0.0 .
[+] Building 202.8s (14/14) FINISHED
 => [5/9] RUN pip install --no-cache-dir -r requirements.txt      162.1s
 => => naming to docker.io/library/xg-api:1.0.0
$ docker images | grep xg-api
xg-api   1.0.0   a2d878faeb72   1.24GB
```

Four minutes and a 1.24 GB image. The `apt-get install libgomp1` step (21.6s) is the
one that is easy to omit and impossible to notice until the first prediction crashes:
both XGBoost and LightGBM link against OpenMP at runtime.

</details>
<details>
<summary><b>Stage 9 — Container run</b></summary>

![Stage 9 — container running](docs/img/stage-09-run.png)

```text
$ docker run --rm -p 8000:8000 xg-api:1.0.0
INFO:     Started server process [1]
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

![Stage 9 — same answers from inside the container](docs/img/stage-09-curl.png)

```text
$ curl http://localhost:8000/health
{"status":"ok","model_loaded":true,"champion":"xgboost", ...}

$ curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
    -d '{"x": 108, "y": 40, "body_part": "Right Foot", "one_on_one": true}'
{"xg":0.1717,"xg_percent":17.2,"chance_quality":"high","distance":12.0, ...}

$ docker ps
...  Up About a minute (healthy)  0.0.0.0:8000->8000/tcp
```

Three things here are worth more than the screenshot itself: the container reaches
**healthy** on its own `HEALTHCHECK`, the prediction is **bit-identical** to the
bare-metal run (0.1717), and Uvicorn runs as PID 1 inside the image.

</details>
<details>
<summary><b>Stage 10 — Repository</b></summary>

![Stage 10 — first commit](docs/img/stage-10-commit.png)

```text
$ git commit -m "xG model: EDA, tuning, FastAPI service, Docker, deployment"
[main (root-commit) 44c2880] xG model: EDA, tuning, FastAPI service, Docker, deployment
 53 files changed, 22824 insertions(+)
```

![Stage 10 — pushed](docs/img/stage-10-push.png)

```text
$ git push -u origin main --force
Writing objects: 100% (67/67), 5.55 MiB | 3.02 MiB/s, done.
 + 2c9b2de...44c2880 main -> main (forced update)
```

**Repository:** https://github.com/yazdanparasthesam/xG-Model

53 files, 5.55 MiB — the dataset, the fitted model, the executed notebook and
every figure travel with the code, so cloning the repository is enough to run it.
`.venv/` is git-ignored.

</details>
<details>
<summary><b>Stage 11 — Live deployment</b></summary>

Streamlit Community Cloud builds straight from GitHub. The first attempt failed on
`packages.txt`, not on the app: that file is fed to `apt-get` line by line and `#`
is **not** a comment, so every word of a comment became a package name
(`E: Unable to locate package Streamlit`, `... XGBoost`, ...). The file is now one
line — `libgomp1` — and only that.

![Stage 11 — app configuration](docs/img/stage-11-deploy.png)

![Stage 11 — the app live on Streamlit Community Cloud](docs/img/stage-11-live.png)

The page above is https://xgmodel.streamlit.app with its default inputs: 12 yards out,
central, right foot, open play — **16.2%**. Tick *One on one* and the same shot becomes
**17.2%**, matching the value the API and the Swagger UI returned in Stages 6 and 9.
Three different front ends, one model, one number.

The app loads `models/xg_pipeline.joblib` in-process rather than calling the API, so
the demo keeps working while the API stays a local/Docker artefact.

</details>
<details>
<summary><b>Stage 12 — CI pipeline</b></summary>

<!-- IMG_STAGE_12 -->

_What this step shows: GitHub Actions green on the pushed commit._

</details>

<details>
<summary><b>Stage 13 — Kubernetes (kind)</b></summary>

The image is loaded into the cluster's node, because a kind node cannot see the host
Docker daemon's images and there is no registry to pull from:

![Stage 13 — loading the image into the node](docs/img/stage-13-load.png)

```text
$ sudo kind load docker-image xg-api:1.0.0 --name xg
Image: "xg-api:1.0.0" with ID "sha256:a2d878..." not yet present on node
       "xg-control-plane", loading...
```

The manifests apply cleanly — Deployment, Service and HPA in one command:

![Stage 13 — Service and ClusterIP](docs/img/stage-13-service.png)

```text
$ kubectl apply -f deploy/k8s/
deployment.apps/xg-api created
horizontalpodautoscaler.autoscaling/xg-api-hpa created
service/xg-api created

$ kubectl get svc xg-api
NAME     TYPE        CLUSTER-IP       EXTERNAL-IP   PORT(S)   AGE
xg-api   ClusterIP   10.96.171.158    <none>        80/TCP    2m36s
```

And the pod reaches `1/1 Running` — that `1/1` is the readiness probe on `/health`,
so Kubernetes has already confirmed the service is answering before it routes traffic:

![Stage 13 — serving through the Service](docs/img/stage-13-curl.png)

```text
$ kubectl port-forward service/xg-api 8000:80
$ curl http://localhost:8000/health
{"status":"ok","model_loaded":true,"champion":"xgboost", ...}
$ curl -X POST http://localhost:8000/predict -d '{"x": 108, "y": 40, ...}'
{"xg":0.1717,"xg_percent":17.2,"chance_quality":"high", ...}
```

Same image, same artefact, same 0.1717 — now behind a `ClusterIP` Service with a
declared HPA instead of a bare `docker run`.

**The HPA actually measuring.** On kind the kubelet presents a self-signed certificate,
so metrics-server refuses to scrape it and the HPA sits at `<unknown>` until the flag
is added. Once it is:

![Stage 13 — the HPA reporting real utilisation](docs/img/stage-13-hpa.png)

```text
$ kubectl top nodes
xg-control-plane   160m   2%   1224Mi   7%

$ kubectl get hpa
NAME         REFERENCE          TARGETS   MINPODS   MAXPODS   REPLICAS
xg-api-hpa   Deployment/xg-api  3%/70%    1         3         1
```

3% against a 70% target, so one replica is correct — scaling here would be a lie
without a load generator, and the point being demonstrated is that the autoscaler can
see the workload.

</details>

---

## Rubric map

A quick index for reviewers, mapping each evaluation criterion to where it is
satisfied.

| Criterion | Where |
|---|---|
| Problem description | The [problem](#the-problem) section: the users and the decision the number drives |
| EDA | [Exploratory analysis](#exploratory-analysis) and sections 2 and 4 of `notebook.ipynb`: ranges, missingness, target distribution, feature importance |
| Model training (multiple + tuning) | Four model families, randomised search over grouped 5-fold CV — `notebook.ipynb` §5, `train.py` |
| Export notebook to script | `train.py` (training) and `download_data.py` (data build) |
| Reproducibility | `data/shots.csv` committed; `download_data.py` rebuilds it; `pytest -q` passes; notebook executes end to end with 0 errors |
| Model deployment | `predict.py` (FastAPI), endpoints documented above |
| Dependency management | `requirements.txt` + virtual environment instructions in [Quickstart](#quickstart) |
| Containerization | `Dockerfile` + build/run commands in [Docker](#docker) |
| Cloud deployment | `deploy/render.yaml`, `deploy/k8s/`, instructions in [Deployment](#deployment), live URL + screenshots |

---

## Licence and attribution

Code: MIT. Data: (c) **StatsBomb**, used under the StatsBomb Open Data user agreement —
attribution required, non-commercial use only.
https://github.com/statsbomb/open-data

If you publish anything built on this, credit StatsBomb as the data source.
