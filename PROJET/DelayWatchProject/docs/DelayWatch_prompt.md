# Prompt — Build the DelayWatch project from its skeleton

> Paste everything below into your coding agent (e.g. Claude Code), opened **inside** `C:\Users\Razer\Desktop\DelayWatchProject`.
> Before starting, copy `C:\Users\Razer\Desktop\DelayWatch\etude-de-conception.md` (and `architecture.svg` / `architecture.png`) into `DelayWatchProject\docs\` so the agent can read the design study.

---

## 0. Your role and the goal

You are a senior ML engineer working on a university MLOps project (subject 7, "DelayWatch": predicting late deliveries on the DataCo Smart Supply Chain dataset). The repository `DelayWatchProject` already contains the **complete folder structure, but every file is empty (0 bytes)** except `avancement.md`. Your job is to fill every file with working, tested, documented code, phase by phase, in strict accordance with the design study.

The finished project must: ingest and clean the DataCo CSV without personal data or leakage, train baselines + classifiers (variants A and B) + a delay regressor with a temporal split, track everything in MLflow and DVC, serve predictions through a secured FastAPI API, store predictions and decisions in PostgreSQL, display them in a Streamlit dashboard, monitor drift, run in Docker Compose, pass CI on GitHub Actions, and be deployable/rollbackable by changing one line in a `.env`.

---

## 1. Sources of truth (read these FIRST, in this order)

1. `docs/etude-de-conception.md`: the design study (final, 19/11/2026). **It is the specification.** Every feature, column decision, metric, threshold and acceptance criterion comes from it. Do not contradict it; if you must deviate, write an ADR explaining why.
2. `avancement.md`: progress log. **Important:** steps 1–7 describe files that were only *created empty*; the content described there (client, CLI, drift, CI, deploy, ADRs 005/006, choix-modele) is the **intended design** for those files and you must implement it exactly as described (names, routes, headers, behaviours).
3. `docs/architecture.svg`: the target architecture.

Before writing any code, read these three files completely and reply with a short summary of (a) the prediction task and its two variants, (b) the forbidden columns, (c) the temporal split, (d) the acceptance criteria. Then wait for my "go".

---

## 2. Non-negotiable rules

### 2.1 Data leakage (the most important rule of the project)
- `Days for shipping (real)`, `Delivery Status`, `Late_delivery_risk` are known only **after delivery**. They must **never** be model inputs and **never** appear in the API request schema.
  - `Late_delivery_risk` = classification target.
  - `Days for shipping (real) − Days for shipment (scheduled)` = regression target (delay in days).
  - `Delivery Status` = used only to filter cancelled orders.
- Also excluded from inputs: `Benefit per order`, `Order Profit Per Order`, `Order Item Profit Ratio`, `Order Status` and detailed payment statuses (design study §4.1).
- **Verify variant B for hidden leakage:** in Week 1 exploration, check whether `shipping date (DateOrders) − order date (DateOrders)` (in days) equals `Days for shipping (real)` on most rows. **If it does, variant B would leak the target.** In that case STOP, show me the numbers, and propose options (e.g. drop B, or redefine B's feature) in a draft ADR. Do not silently continue.
- All encoders/scalers/imputers are fitted **on the training set only**, inside a scikit-learn `Pipeline` / `ColumnTransformer`.
- A pytest test (`tests/test_schema_no_leak.py`) must prove that the API schema contains none of the forbidden or personal fields, and that a request containing them is rejected with HTTP 422.

### 2.2 Personal data
- Drop at ingestion, **before anything is written to `data/processed/` or versioned with DVC**: `Customer Fname`, `Customer Lname`, `Customer Email`, `Customer Password`, `Customer Street`, `Customer Zipcode`, `Customer City`, `Customer State`, `Customer Id`, `Order Customer Id`, `Latitude`, `Longitude`, `Order Zipcode`, `Product Image`, `Product Description`. Keep only market / region / country as geography.
- Never log raw requests containing anything other than the allowed schema fields.
- The optional RAG LLM never receives order or customer data, only the fictional procedure documents.

### 2.3 Engineering rules
- Python **3.11**. Package name `delaywatch`. Identifiers in English; **docstrings, comments, docs, ADRs, UI text and `avancement.md` in French** (consistent with the existing project).
- Type hints everywhere; `ruff` clean (rules `E,F,I,B,UP`, line length 100).
- No hard-coded paths, dates or hyper-parameters in code: everything comes from `params.yaml` or environment variables via `delaywatch/config.py`.
- Reproducibility: `random_state` / seeds from `params.yaml` (`seed: 42`).
- **Never invent results.** No metric, number or "the model reaches X" in any doc unless it comes from a run you actually executed. Use `À COMPLÉTER après exécution` placeholders otherwise.
- Never commit secrets: the real `.env` is gitignored; only `.env.example` files with placeholder values.
- The real dataset is **not** available in CI. Everything that runs in CI (training, tests) must work on a **synthetic sample** generated by code (see §5.1).
- I work on **Windows**. Every command in the README must also have a PowerShell-compatible equivalent (the `Makefile` is a convenience, not a requirement).
- Do not delete or rename existing files/folders without asking. Do not touch `C:\Users\Razer\Desktop\DelayWatch\` (original study, read-only).

### 2.4 Working method
- Work **one phase at a time** (§4). At the end of each phase:
  1. run `ruff check .` and `pytest -q` and show me the output;
  2. append a new step to `avancement.md` (date, what was done, files touched, what remains), and in the first update **correct the log** to say that steps 1–7 only created empty files and were implemented in the phase where you actually filled them;
  3. stop and give me a summary of 5–10 lines, then wait for my "go".
- If something in the spec is ambiguous, list the options with a recommendation and ask; do not guess silently on anything that affects metrics, schema or data.

---

## 3. Dataset facts you must handle

- File: `data/raw/DataCoSupplyChainDataset.csv` (≈180,519 rows × 53 columns). **Encoding is latin-1 (ISO-8859-1)**, not UTF-8: read with `encoding="latin-1"`.
- I download it manually from Kaggle ("DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS", shashwatwork). If it is missing when you need it, stop and ask me; do not try to download it yourself.
- Dates `order date (DateOrders)` and `shipping date (DateOrders)` are strings like `1/31/2018 22:56`: parse with an explicit format (`%m/%d/%Y %H:%M`), not inference.
- One row = one **order item**. Predictions are at **order level** (`Order Id`). Aggregate: total quantity (`Order Item Quantity` sum), total value (`Order Item Total` sum), sales (`Sales` sum), number of items, main category / department (the one with the highest item total; tie → first alphabetically). Per-order constant columns (dates, mode, market, region, country, segment, type, scheduled days, targets) take the first value, and you must **assert they are constant within each order** (log and count violations).
- Cancelled orders: drop rows where `Delivery Status == "Shipping canceled"` or `Order Status in {"CANCELED", "SUSPECTED_FRAUD"}`. Log how many orders were removed.
- Expected categorical values (verify on the data, don't trust blindly):
  - `Shipping Mode`: Standard Class, Second Class, First Class, Same Day
  - `Market`: Africa, Europe, LATAM, Pacific Asia, USCA
  - `Type` (payment): DEBIT, TRANSFER, CASH, PAYMENT
  - `Customer Segment`: Consumer, Corporate, Home Office
- Check and report the relation between `Shipping Mode` and `Days for shipment (scheduled)` (it may be almost deterministic); mention it in `docs/choix-modele.md`.
- Check late-rate per period: report if the late rate or the category set changes strongly in late 2017 / 2018 (drift that the temporal test will expose).

---

## 4. Phases

### Phase 0: Project configuration (fills empty config files)

| File | Content |
|---|---|
| `pyproject.toml` | `[project]` name `delaywatch`, version `0.1.0`, `requires-python = ">=3.11"`, dependencies, optional groups `dev` (pytest, pytest-cov, ruff, httpx) and `rag`; `[project.scripts] delaywatch-predict = "delaywatch.cli:main"`; `[tool.ruff]` config; setuptools package discovery for `delaywatch*`. |
| `requirements.txt` | Full dev/training environment (pandas, numpy, pyarrow, scikit-learn, xgboost **or** lightgbm (pick one and justify in ADR 004), shap, matplotlib, mlflow, dvc, fastapi, uvicorn[standard], pydantic>=2, pydantic-settings, sqlalchemy>=2, psycopg[binary], httpx, streamlit, joblib, pyyaml, slowapi, pytest, ruff). Use lower-bound pins compatible with current stable releases; don't invent exact versions you haven't installed. |
| `requirements-docker.txt` | **Runtime only** (no mlflow server, no dvc, no pytest, no matplotlib if not needed): fastapi, uvicorn, pydantic, pydantic-settings, sqlalchemy, psycopg, scikit-learn, xgboost/lightgbm, pandas, numpy, joblib, pyyaml, httpx, streamlit, shap (if the API returns top factors), slowapi. Same versions as `requirements.txt`. |
| `pytest.ini` | `testpaths = tests`, `addopts = -q`, markers: `slow`, `docker` (skipped unless Docker available), `needs_data` (skipped unless the real CSV exists). |
| `.gitignore` | Python, venvs, `.env`, `data/raw/*` and `data/processed/*` except `.gitkeep` and `*.dvc`, `models/*` except `.gitkeep`, `mlruns/`, `mlartifacts/`, `logs/*` except `.gitkeep`, `reports/figures/*` except `.gitkeep`, `.pytest_cache/`, `.ruff_cache/`, `*.db`, `.ipynb_checkpoints/`, IDE folders. |
| `.dockerignore` | Everything not needed in the image: `.git`, `data/`, `mlruns/`, `notebooks/`, `tests/`, `docs/`, `reports/`, `logs/`, `models/` (model arrives by read-only volume, see ADR 005), `.env`, caches, venvs. |
| `.dvcignore` | Caches and temp files. |
| `.env.example` | `DELAYWATCH_API_KEY=change-me`, `DATABASE_URL=postgresql+psycopg://delaywatch:delaywatch@db:5432/delaywatch`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `DELAYWATCH_MODEL_DIR=/app/models`, `DELAYWATCH_API_URL=http://api:8000`, `DELAYWATCH_CORS_ORIGINS=http://localhost:8501`, `DELAYWATCH_RATE_LIMIT=60/minute`, `DELAYWATCH_LOG_DIR=/app/logs`, optional `RAG_LLM_API_KEY=` (empty). |
| `params.yaml` | See below. |
| `Makefile` | Targets: `install`, `sample-data`, `ingest`, `preprocess`, `split`, `train`, `evaluate`, `test`, `lint`, `api`, `ui`, `docker-build`, `up`, `down`, `simulate`, `drift`. Each target = one command also documented in the README for PowerShell. |
| `README.md` | In French: goal, architecture image, setup (venv, `pip install -e .[dev]`), getting the data, DVC, training, launching API/UI locally and with Docker, tests, CI, deployment and rollback, project structure, licences/citation of the dataset (CC0 Kaggle + CC BY 4.0 Mendeley, DOI 10.17632/8gx2fvg2k6.5, Constante, Silva, Pereira). |
| `delaywatch/config.py` | Loads `params.yaml` (dataclass or pydantic model) + environment settings (`pydantic-settings`, prefix `DELAYWATCH_`). Exposes `PROJECT_ROOT`, `get_params()`, `get_settings()`. Lists in **one place** the constants `TARGET_CLASSIF`, `TARGET_REGRESSION`, `LEAKAGE_COLUMNS`, `PERSONAL_COLUMNS`, `EXCLUDED_COLUMNS`, `FEATURES_A`, `FEATURES_B`. |

`params.yaml` (minimum):
```yaml
seed: 42
data:
  raw_path: data/raw/DataCoSupplyChainDataset.csv
  encoding: latin-1
  date_format: "%m/%d/%Y %H:%M"
  processed_dir: data/processed
split:
  train_end: "2016-12-31"
  val_start: "2017-01-01"
  val_end: "2017-06-30"
  test_start: "2017-07-01"
model:
  classifier: xgboost          # or lightgbm, cf. ADR 004
  classifier_params: {}        # filled after tuning on validation
  regressor: xgboost
  regressor_params: {}
threshold:
  strategy: max_f1_on_val      # chosen on validation only
acceptance:
  f1_variant_a_min: 0.75
  f1_variant_a_gain_vs_baseline: 0.05
  mae_regression_max_days: 1.5
  f1_variant_b_min: 0.80
baseline_b:
  prep_days_threshold: 2
clustering:
  k_range: [2, 8]
drift:
  min_requests: 30
  mean_shift_threshold: 0.5    # document the choice in ADR 006 / rapport
api:
  version_prefix: /v1
```

**Done when:** `pip install -e .[dev]` works, `ruff check .` passes, `pytest` runs (even with few tests), `python -c "import delaywatch"` works, `delaywatch-predict --help` works (stub allowed in this phase).

---

### Phase 1: Data (design study §4, week 1)

**`delaywatch/data/ingest.py`**
- `load_raw(path: Path | None = None) -> pd.DataFrame`: reads with latin-1, checks the 53 expected columns exist (clear error listing missing columns).
- `drop_personal_columns(df) -> pd.DataFrame`: removes `PERSONAL_COLUMNS`; asserts none remain.
- `filter_cancelled(df) -> pd.DataFrame`: see §3; returns df and logs the count.
- `main()`: raw → drop personal → filter → write `data/processed/clean_items.parquet`. CLI via `python -m delaywatch.data.ingest`.

**`delaywatch/data/preprocess.py`**
- `parse_dates(df)`: explicit format.
- `aggregate_orders(df) -> pd.DataFrame`: one row per `Order Id` (§3), with constancy assertions.
- `build_targets(df)`: `late` (from `Late_delivery_risk`) and `delay_days = real − scheduled`.
- `main()`: writes `data/processed/orders.parquet`.

**`delaywatch/data/features.py`**
- `add_calendar_features(df)`: weekday, month, year, (optionally) quarter from order date.
- `add_prep_time(df)`: `prep_days` = (shipping date − order date) in days, **variant B only**.
- `build_preprocessor(variant: Literal["A","B"]) -> ColumnTransformer`: one-hot for low-cardinality categoricals (`Shipping Mode`, `Market`, `Type`, `Customer Segment`, `Department Name`, `Order Region`, `Category Name` with `handle_unknown="ignore"`), **frequency encoding for `Order Country`** (custom transformer fitted on train only, unknown → 0), scaling of numeric features for linear models.
- `FEATURES_A` / `FEATURES_B` used everywhere (no duplicated lists).

**`delaywatch/data/split.py`**
- `temporal_split(df) -> tuple[train, val, test]` using `params.yaml` dates on order date.
- Writes `train.parquet`, `val.parquet`, `test.parquet` and a `split_report.json` (sizes, date ranges, late rate per split).

**`delaywatch/data/sample.py` (new file, needed for CI)**
- `make_sample(n_orders=3000, seed=42) -> pd.DataFrame` generating a **synthetic raw CSV** with the same 53 column names and types, dates spread over 2015–2018 so the split works, plausible late rates (~55 %), fake personal columns filled with `XXXXXXXXX`. Command `python -m delaywatch.data.sample --out data/raw/sample.csv`. The pipeline must accept `--raw-path` to run on it.

**Tests to write**
- `tests/conftest.py`: fixtures `raw_sample_df` (from `make_sample`, small n), `orders_df`, `tmp_project` (tmp dirs + params override), `api_client` (FastAPI `TestClient` with test API key and SQLite DB).
- `test_ingest.py`: personal columns removed; cancelled/fraud removed; missing-column error; latin-1 read works (write a sample with an accented char like "Lyon, Rhône" and read it back).
- `test_preprocess.py`: one row per order; sums correct on a hand-made 2-order example; `delay_days` correct; constancy violation detected.
- `test_split.py`: no overlap; `max(train) < min(val)`, `max(val) < min(test)`; every row assigned once; split boundaries from params.
- `test_schema_no_leak.py` (data part): `FEATURES_A` and `FEATURES_B` contain no leakage/personal column; `FEATURES_A` doesn't contain `prep_days`.

**Exploration notebook** `notebooks/01_exploration.ipynb` (run on the real data if present): late rate by mode, market, category, month; distribution of `delay_days`; effect of scheduled days; leakage check of `real` and `Delivery Status`; **the variant-B leakage check of §2.1**; per-period late rate. Save the key figures to `reports/figures/`.

**Done when:** pipeline runs end-to-end on the sample (and on the real CSV if I've provided it), tests pass, and you've reported the real numbers (rows before/after, orders, late rate per split, variant-B check result).

---

### Phase 2: Models, tracking, DVC (design study §3, §5, week 2)

**`delaywatch/models/baselines.py`**
- `MajorityBaseline` ("all late"), `RateByModeMarketBaseline` (historical late rate per mode × market from train, fallback to mode rate, then global rate; predicts proba, alert if rate ≥ 0.5 or chosen threshold), `MeanDelayByModeBaseline` (regression), `PrepTimeRuleBaseline` (variant B: `prep_days > 2` → late). All with scikit-learn–style `fit` / `predict` / `predict_proba`.

**`delaywatch/models/train_classifier.py`**
- For variant A and B: train in order of complexity: LogisticRegression → RandomForest → XGBoost/LightGBM, each as a full `Pipeline(preprocessor, model)`. Light tuning on **validation only** (small grid or a few configurations, documented). Select the best on validation F1(late).
- Save `models/classifier_A.joblib`, `models/classifier_B.joblib`.
- CLI: `python -m delaywatch.models.train_classifier --variant A|B|all`.

**`delaywatch/models/threshold.py`**
- `choose_threshold(y_true, proba, strategy="max_f1_on_val") -> float` on the validation set; returns threshold and the val curve (saved as figure).

**`delaywatch/models/train_regressor.py`**
- Linear regression → XGBoost/LightGBM regressor on `delay_days`, variant A features (and B if valid). Save `models/regressor_A.joblib`.

**`delaywatch/models/evaluate.py`**
- Evaluate **once** on the test set: F1, recall, precision (class late), ROC-AUC, confusion matrix, cost table (FN / FP counts), MAE; for every model **and every baseline**. Also metrics **per market** (bias monitoring, design study §8 Q8).
- Writes `reports/metrics.json`, `reports/figures/*.png` (confusion matrices, ROC, per-market F1), and checks each acceptance criterion from `params.yaml` → `reports/acceptance.json` with `passed: true/false` per criterion. **If a criterion fails, report it honestly; do not change the criteria.**

**`delaywatch/models/explain.py`**
- Global importance + SHAP for the tree model; `explain_one(pipeline, X_row, top_k=3) -> list[{"feature", "value", "contribution"}]` used by the API (fast: use `TreeExplainer`, precomputed once at startup).

**`delaywatch/models/clustering.py`**
- K-means on mode × market segments described by late rate, mean delay and volume; choose k in `k_range` by silhouette; save `reports/segments.csv` + figure. Unsupervised step required by the study.

**`delaywatch/tracking.py`**
- `start_run(name, params)`, logs params, metrics, the **`data_md5`** (MD5 of the processed train file), git commit hash if available, artefacts (model, figures). Local store `./mlruns`, experiment `delaywatch`.
- Writes `models/model_info.json`: `{"version", "trained_at" (ISO UTC), "data_md5", "variants": {"A": {"model", "threshold", "metrics_val", "features"}, "B": {...}}, "regressor": {...}}`. Version = `params` version or `git describe`, else `0.1.0+<short md5>`.

**`dvc.yaml`**
- Stages `ingest → preprocess → split → train_classifier → train_regressor → evaluate` with correct `deps`, `params` (sections of `params.yaml`), `outs`, `metrics` (`reports/metrics.json` with `cache: false`). Explain in the README: `dvc add data/raw/DataCoSupplyChainDataset.csv` (creates the `.dvc` file, not created by hand), `dvc repro`, `dvc push/pull` (remote to configure).

**Tests**
- `test_baselines.py`: each baseline on a toy dataset with known answer; fallback logic of `RateByModeMarketBaseline`.
- `test_models.py`: training on the sample produces a pipeline with `predict_proba` in [0,1]; reproducible with the same seed; threshold in (0,1); `evaluate` produces all expected keys; the pipeline refuses a dataframe containing a leakage column (or ignores it, decide and test).
- `test_tracking.py`: a run logs `data_md5`; `model_info.json` written with required keys (use a tmp MLflow URI).

**Docs:** fill `docs/choix-modele.md` (French): comparison table of all models + baselines on validation and test, chosen model per variant, threshold, justification; only real numbers.

**Done when:** `make train` / `dvc repro` runs on the sample in CI time (< 3 min) and on the real data locally; `reports/acceptance.json` exists; you've shown me the real comparison table.

---

### Phase 3: API + database (design study §6, week 3)

**`delaywatch/api/schemas.py`** (Pydantic v2, `model_config = ConfigDict(extra="forbid")` on every input model)
- `PredictRequest`:
  - `order_ref: str | None` (client's own reference, max 64 chars, optional)
  - `order_date: datetime`
  - `scheduled_days: int` (0–10)
  - `shipping_mode: Literal["Standard Class","Second Class","First Class","Same Day"]`
  - `market: Literal["Africa","Europe","LATAM","Pacific Asia","USCA"]`
  - `order_region: str`, `order_country: str` (max lengths)
  - `category_name: str`, `department_name: str`
  - `quantity_total: int > 0`, `sales: float ≥ 0`, `order_total: float ≥ 0`, `n_items: int ≥ 1`
  - `payment_type: Literal["DEBIT","TRANSFER","CASH","PAYMENT"]`
  - `customer_segment: Literal["Consumer","Corporate","Home Office"]`
  - `shipping_date: datetime | None = None` → if present (and ≥ order_date, validated) the API uses **variant B**, else **variant A** (if B was dropped in Phase 1, return A and say so in the response).
- `PredictResponse`: `prediction_id`, `variant`, `late_probability`, `alert: bool`, `threshold`, `estimated_delay_days`, `priority_score` (= probability × order_total, design study §3), `top_factors: list[Factor]`, `known_features: list[str]`, `model_version`, `computed_at`.
- `DecisionRequest`: `prediction_id`, `action: Literal["upgrade_shipping","prioritize_warehouse","notify_customer","no_action"]`, `decided_by: str`, `note: str | None`.
- `HealthResponse`, `ModelInfoResponse`, `StatsResponse`.

**`delaywatch/api/security.py`**
- API key in header **`X-API-Key`**, compared with `secrets.compare_digest` to `DELAYWATCH_API_KEY`; the app **refuses to start** if the key is missing or equals `change-me` (except when `DELAYWATCH_ENV=test`).
- Rate limit via `slowapi` from `DELAYWATCH_RATE_LIMIT`, keyed by API key (fallback IP). 429 on excess.
- CORS restricted to `DELAYWATCH_CORS_ORIGINS`.

**`delaywatch/api/main.py`**
- Lifespan: load `model_info.json` + joblib models from `DELAYWATCH_MODEL_DIR` once; create DB tables if needed; build SHAP explainers once.
- Routes:
  - `GET /health` (no auth): status, model loaded, model version, DB reachable.
  - `POST /v1/predict` (auth): returns `PredictResponse`, stores the prediction in DB, calls `log_prediction`.
  - `GET /v1/predictions?only_alerts=true&limit=100&market=...` (auth): queue sorted by `priority_score` desc (for the UI and warehouse manager).
  - `POST /v1/decisions` (auth): records the human decision (design study §8 Q6).
  - `GET /v1/model-info` (auth).
  - `GET /stats` (auth): number of requests, alert rate overall and **per market**, mean probability, latency p50/p95, last drift result.
- **Logging middleware**: for each request, one JSON line in `logs/requests.jsonl` (timestamp, path, status, latency ms, key id hashed, **never the full key**). `log_prediction()` writes allowed input fields + output to `logs/predictions.jsonl` (used by drift).
- OpenAPI: title "DelayWatch API", description in French, examples on schemas, tags.
- Errors: clean JSON errors; 503 if model not loaded.

**`delaywatch/db/`**
- `models.py` (SQLAlchemy 2.0 typed ORM): `Prediction` (id, order_ref, created_at, variant, probability, alert, threshold, estimated_delay_days, priority_score, model_version, market, shipping_mode, input_json), `Decision` (id, prediction_id FK, action, decided_by, note, created_at).
- `session.py`: engine from `DATABASE_URL`; SQLite allowed for tests/local (`sqlite:///./delaywatch.db`); `get_session` dependency.
- `init.sql`: equivalent PostgreSQL DDL + indexes (created_at, alert, priority_score), mounted in the `db` container.
- Optional: `predict.py` at package root holds the pure prediction logic (`predict_order(request, artefacts) -> dict`), so API, CLI and simulate share it.

**Tests**
- `test_api.py`: health; predict A; predict B (with shipping_date); 401 without/with wrong key; 422 on bad enum, negative quantity, shipping_date < order_date; predictions list sorted; decision stored; stats keys; model-info.
- `test_schema_no_leak.py` (API part): JSON schema of `PredictRequest` has no field matching forbidden/personal names (case-insensitive, also snake_case variants like `days_for_shipping_real`, `delivery_status`, `late_delivery_risk`, `customer_email`…); a request containing any of them → 422.
- `test_security.py`: compare_digest used / wrong key 401; rate limit returns 429 (set a low limit in test); app refuses to start with `change-me` outside test env; CORS header only for allowed origin; full key never appears in logs.

**Done when:** `uvicorn delaywatch.api.main:app` serves `/docs`, all API tests pass on SQLite.

---

### Phase 4: Client, CLI, interface (week 4)

**`delaywatch/client.py`** (as described in `avancement.md` step 2)
- `class DelayWatchClient(base_url, api_key, timeout=10)` using `httpx.Client`; methods `health()`, `predict(payload: dict) -> dict`, `predictions(...)`, `decide(...)`, `stats()`, `model_info()`.
- Raises `APIError(status_code, detail)` on non-2xx and on connection errors (clear French message).

**`delaywatch/cli.py`**
- Command `delaywatch-predict` (argparse): `--json file.json` or individual flags, `--api-url` (default env `DELAYWATCH_API_URL`), `--api-key` (default env), `--format text|json`. Prints risk, alert, estimated delay, variant, top factors. Exit code ≠ 0 on error.

**`ui/app.py`** (Streamlit, French UI; calls the API **only through `DelayWatchClient`**, URL `http://api:8000` in Docker)
- Page "File des commandes à risque": table from `/v1/predictions`, filters (market, mode, alerts only), sorted by priority; click/select a row → detail.
- Page "Nouvelle commande": form → `/v1/predict`; shows **risk %, alert, estimated delay in days, variant used, known features, model version, computation time** (acceptance criterion) and top 3 factors; buttons for the decision → `/v1/decisions`.
- Page "Pilotage": `/stats`: alert rate per market vs real late rate (if available), drift status.
- Page "Assistant procédures" only if RAG enabled.
- Graceful error display if the API is down (no stack trace).

**Tests**
- `test_client.py`: with `httpx.MockTransport` or `respx`: success, 401 → `APIError`, timeout → `APIError`, header `X-API-Key` sent.
- `test_ui.py`: `streamlit.testing.v1.AppTest` loads `ui/app.py` with a mocked client, no exception, key texts present.
- `test_package.py`: package importable, version defined, `delaywatch-predict --help` exit code 0 (subprocess), entry point declared in `pyproject.toml`.

---

### Phase 5: Monitoring (as described in `avancement.md` step 3)

**`delaywatch/drift.py`**
- Reference statistics (mean, std per numeric feature: `scheduled_days`, `quantity_total`, `order_total`, `sales`, `n_items`, + share per category for mode/market) computed from the **training set** at training time and saved in `models/reference_stats.json`.
- `mean_shift(recent, ref) = |mean_recent − mean_ref| / std_ref` per numeric feature; computed only if **≥ 30** logged predictions (`params.drift.min_requests`), otherwise status "pas assez de requêtes".
- Output per feature + global status; message **« DÉRIVE »** when any feature exceeds `mean_shift_threshold`. Also monitor alert-rate shift per market.
- CLI `python -m delaywatch.drift --log logs/predictions.jsonl`; result also exposed in `/stats`.

**`delaywatch/simulate.py`**
- Sends N simulated orders (sampled from the test set, or the synthetic generator) to the API via the client; option `--shift` to send shifted orders (e.g. larger `order_total`, more Same Day) to trigger drift. `python -m delaywatch.simulate --n 100 [--shift]`.

**Tests:** `test_monitoring.py`: below 30 → no verdict; identical distribution → no drift; shifted → « DÉRIVE »; request/prediction logs written with the expected keys and no forbidden fields.

---

### Phase 6: Docker, Compose, CI, deployment (avancement steps 1, 5, 6)

**`Dockerfile`** (single image for API and UI)
- `python:3.11-slim`, env `PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1`; install `requirements-docker.txt` **before** copying code (layer cache); copy `delaywatch/`, `ui/`, `pyproject.toml`; `pip install --no-deps .`; non-root user; `EXPOSE 8000 8501`; `HEALTHCHECK` on `/health`; default `CMD uvicorn delaywatch.api.main:app --host 0.0.0.0 --port 8000`. **No model and no data in the image.**

**`compose.yaml`** (dev)
- `api`: build `.`, `env_file: .env`, volume `./models:/app/models:ro`, `./logs:/app/logs`, port 8000, depends_on `db` (healthy).
- `ui`: same image, command `streamlit run ui/app.py --server.port 8501 --server.address 0.0.0.0`, env `DELAYWATCH_API_URL=http://api:8000`, port 8501, depends_on `api`.
- `db`: `postgres:16`, env from `.env`, volume for data, `./delaywatch/db/init.sql` mounted in `/docker-entrypoint-initdb.d/`, healthcheck `pg_isready`, port not exposed publicly (or only 127.0.0.1).

**`.github/workflows/ci.yml`**
- Trigger: push, pull_request, tags `v*`.
- Job `test`: checkout → setup-python 3.11 with pip cache → `pip install -e .[dev]` → `ruff check .` → generate sample data → run training pipeline on the sample → `pytest -q` (markers `docker` and `needs_data` skipped) → upload `models/` as artefact.
- Job `image` (needs `test`): docker build; on tag `v*` only: login to `ghcr.io` with `GITHUB_TOKEN` (`permissions: packages: write`), push `ghcr.io/<owner>/delaywatch:<tag>` and `:latest`.
- Comment at top: GitHub reads workflows only at repo root; if the project is in a subfolder, set `defaults.run.working-directory`.

**`deploy/compose.yaml` + `deploy/.env.example`**
- Deployment **without Python or source code**: uses `image: ${DELAYWATCH_IMAGE}` (e.g. `ghcr.io/<owner>/delaywatch:v0.5.0`) for api and ui, `db` as above, models mounted read-only from `./models`. Rollback = change the `DELAYWATCH_IMAGE` line and `docker compose up -d`. Document this in the README and ADR 006.

**Tests**
- `test_docker.py` (marker `docker`, skipped if Docker absent): Dockerfile exists and installs requirements-docker before COPY of code; non-root user; `.dockerignore` excludes `.env`, `data/`, `models/`; compose has services api/ui/db, models volume `:ro`, ui uses `http://api:8000`. (Static parsing tests run always; real build only with the marker.)
- `test_ci.py`: parse `ci.yml` (yaml): jobs `test` and `image`, `image` needs `test`, ruff before pytest, push only on `refs/tags/v`.

---

### Phase 7: Optional RAG (+2 points)

- `data/rag_docs/`: write 6–10 **fictional** logistic procedure documents in French Markdown (surclassement d'expédition, priorisation entrepôt, notification client, retards par marché, remboursement des frais de port, escalade). Clearly marked "document fictif".
- `delaywatch/rag/index.py`: chunk documents, build an index (TF-IDF by default = works offline; sentence-transformers + FAISS optional via extra `rag`), persist to `models/rag_index/`.
- `delaywatch/rag/assistant.py`: `answer(question) -> {"answer", "sources": [doc, passage]}`; if `RAG_LLM_API_KEY` is set, call the LLM with only retrieved passages; otherwise return the best passages ("mode extractif"). Never send order or customer data.
- API route `POST /v1/assistant` (auth) and UI page. Tests: retrieval returns the right doc for 3 known questions; sources always present.

---

### Phase 8: Documentation and validation report

- `docs/adr/000-modele.md`: ADR template (Contexte, Décision, Alternatives, Conséquences, Statut, Date).
- `001-donnees-et-fuites.md`: excluded columns, personal data, variant-B check result.
- `002-decoupage-temporel.md`: split dates, why not random split, observed drift.
- `003-securite.md`: API key, rate limit, CORS, validation, logs without secrets, threats from §8.
- `004-choix-du-modele.md`: complexity ladder, chosen model, xgboost vs lightgbm choice.
- `005-image-docker.md`: model by read-only volume vs in image, `.dockerignore` content.
- `006-deploiement.md`: image + model arrival, rollback via `.env`, cost, drift threshold choice.
- `docs/rapport-validation.md` (French): data, protocol, results table on the **test set** vs baselines, every acceptance criterion with ✅/❌ from `reports/acceptance.json`, per-market analysis, limits, what's next. Real numbers only.
- Update `docs/etude-de-conception.md` (the copy in the project) as noted in `avancement.md` "Prochaines étapes": ports and CORS in §6, constraint and trade-off for each tool in §7, CI/monitoring/deployment. Keep the original version in the DelayWatch folder untouched.
- Final `avancement.md` update.

---

## 5. Final checklist (verify and report each line before saying "done")

- [ ] Every previously empty file now has meaningful content (list any file you intentionally left empty, with reason; `.gitkeep` files stay empty).
- [ ] `ruff check .` → 0 errors; `pytest -q` → all green (show counts, skipped tests explained).
- [ ] Pipeline runs on the synthetic sample in CI and on the real CSV locally; `dvc repro` works.
- [ ] No leakage column and no personal column anywhere in features, API schema, DB or logs (tests prove it).
- [ ] Variant-B leakage check done and documented.
- [ ] Threshold chosen on validation; test set used once; `reports/acceptance.json` produced; failures reported honestly.
- [ ] API: `/health`, `/v1/predict`, `/v1/predictions`, `/v1/decisions`, `/v1/model-info`, `/stats`, `/docs`; `X-API-Key`; rate limit; CORS; logging middleware.
- [ ] UI shows risk, estimated delay, variant, known features, model version, computation time.
- [ ] `docker compose up` starts api + ui + db; UI reaches API at `http://api:8000`.
- [ ] CI workflow valid; image pushed only on `v*` tags.
- [ ] Deployment from `deploy/` without source code; rollback by one `.env` line.
- [ ] ADRs 000–006, `choix-modele.md`, `rapport-validation.md`, README, `avancement.md` written in French with real numbers only.

Start now with step 1 (read the three source files and summarise), then wait for my "go" before Phase 0.
