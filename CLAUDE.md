# CLAUDE.md (backend)

Guidance for AI coding agents working in this repo (the LifeFriction API). The product spec is the
team's SRS & SDS (IDs like FR-07, BR-05, NFR-R1 below refer to it). The Next.js frontend is a separate repo.

## What this is

FastAPI REST API for LifeFriction, a student productivity app. Each day the student submits a
5-field check-in (sleep, stress, workload, mood, progress). The backend then:

1. **Diagnose**: XGBoost classifies friction as `Fatigue | Distraction | Low Motivation | Cognitive Overload`.
2. **Predict**: two Random Forests predict productivity and focus `Low | Medium | High`. SHAP explains
   them as a top driver and top affector.
3. **Prescribe**: a JITAI rule engine picks one intervention, or Vent Mode in the AI Coach chat (LLM + RAG).

The Consistency and Resistency scores are formulas, not ML.

## Commands (run from the repo root)

```bash
# Prerequisite for the API and API tests: Firebase emulators (config: firebase.json)
firebase emulators:start --only auth,firestore      # Auth :9099, Firestore :8085, UI :4000

uv sync                                   # install (Python 3.11, pinned by .python-version)
cp .env.example .env                      # emulator settings by default
uv run python -m training.train           # train models -> artifacts/v2 (needed for predictions, ~10 s)
uv run python -m training.predict --examples   # model prediction demo
uv run uvicorn app.main:app --reload      # dev server, docs at http://localhost:8000/api/docs
uv run pytest                             # must pass (API tests need the emulators)
uv run ruff check . && uv run ruff format --check .   # must pass
```

Before saying you're done, run `pytest`, `ruff check` and `ruff format --check`, and report failures honestly.
On Windows, `firebase emulators:exec` and killed emulator sessions can leave `java.exe` holding port
8085, so stop it before restarting.

## Architecture

```
app/api/routes/    thin handlers only: validate (schemas) -> call a service -> return
app/services/      ALL business logic. Pure functions where possible (features, scores, jitai)
app/core/firebase.py  Admin SDK app, Firestore client, ID-token verification
app/db/firestore.py   collection layout (users/{uid}/...) + User / LogDoc helpers
app/ml/schema.py   THE feature encoding, shared by training and inference. Never encode features elsewhere.
app/ml/registry.py loads artifacts once (lifespan), predict() = XGBoost -> RFs -> SHAP
app/coach/         safety check -> context -> retrieve technique -> provider (LLM or scripted)
app/core/messages.py  every user-facing string (SRS Table 3.6). Add new strings here, not inline.
training/          offline training (train.py), demo/manual prediction (predict.py), weak-label rules
                   (labeling.py, pending psychologist validation)
```

- **Firebase Auth owns credentials.** Sign-up, password policy, email verification, reset, logout and
  throttling of repeated failures all happen in the browser via the Firebase SDK. The API never sees
  passwords. `get_current_user` verifies the ID token, requires `email_verified` and creates
  `users/{uid}` on first use.
- **Firestore:** everything a student owns lives under `users/{uid}`. Never read or write another
  uid's path (NFR-S4). Account deletion is `recursive_delete(users/{uid})` plus deleting the Auth user.
  Browsers have no Firestore access (`firestore.rules` denies all), so the API is the only gate.
- **Daily log doc id = local date** (`YYYY-MM-DD`). This enforces BR-01 for free. The upsert runs in a
  transaction. Derived results (features, analysis + SHAP, scores, intervention) are embedded in the
  log document, so the dashboard needs one query.
- Avoid queries that need **composite indexes** (an equality filter on one field plus a range or order on
  another). Filter the extra field in Python, or add the index to `firestore.indexes.json`.
- Plain `def` endpoints with the sync Firestore client; FastAPI runs them in a threadpool.
- **Errors:** raise `AppError` / `bad_request()` / `not_found()` / `unauthorized()` from
  `app/core/errors.py`. The response body is always `{code, message, errors?, request_id}`, and
  validation errors are 400 (not 422).
- **Dates:** a "day" is always the student's local calendar day (`user.timezone`; helpers in
  `app/core/timeutil.py`). Store datetimes in UTC.

## Domain rules you must keep

- **BR-01:** one log per user per local date. Re-submitting the same day overwrites the answers and
  keeps the first timestamp and time bucket. Past days are read-only, and the API only accepts today.
- **NFR-R1:** the log is committed before any ML runs, and an ML failure never loses the log. Analysis
  status is `ok | partial | unavailable`. If unavailable, it is retried on dashboard load, up to
  `MAX_ANALYSIS_ATTEMPTS` (3).
- **CON-8 / training–inference consistency (schema v2):** XGBoost friction uses the 4 base inputs
  (sleep, stress, workload, progress). The two RFs use those + **mood** + one-hot friction. Derived
  features (streaks, averages, risk) are stored and drive rules and insights, but they are **not**
  model inputs, because no training data has them.
- **Inputs:** sleep is 4–10 h in 0.5 h steps (FR-07). The enums in `app/domain/enums.py` are the exact
  UI labels.
- **BR-05 Consistency:** `HS = HS − HS·HDP + (1−HS)·Log·HGP`, with HDP 0.025, HGP 0.15 and HS(0)=0
  (configurable in settings). It never resets to zero. Today isn't penalised until the day is over.
  It is recomputed from log dates, so no cron job is needed.
- **BR-06 Resistency:** resisted ÷ (resisted + fell) over negative habits. No row means "not recorded"
  and is never counted. If there are no observations the score is `None`, not 0.
- **BR-15 procrastination risk:** 3 or more signals is High, 2 is Medium. **BR-16:** routine disruption
  is more than 3 h from the usual time (wrap-around aware) and needs at least 5 prior logs.
- **BR-08 JITAI:** first matching rule wins (`services/jitai.py`). The wellbeing rule (High stress plus
  3 or more low-mood days goes to Vent Mode) is deliberately checked first. Rules whose inputs are
  missing are skipped.
- **BR-07 habits:** at most 5 positive and 5 negative active habits, and at least 1 negative must stay
  active. Removing a habit deactivates it (history kept). Auto-ticks from inference rules never
  overwrite a student's own tick.
- **BR-10 / BR-11 auth (now Firebase Auth):** the frontend enforces the password policy (8+ characters,
  a letter and a digit). Firebase throttles repeated failures (`auth/too-many-requests` maps to MSG-02)
  and issues ID tokens that last 1 h. Account deletion requires a sign-in within `RECENT_LOGIN_SECONDS`.
  These are documented deviations from the SRS's exact "5 tries / 15 min" and "30 min token" numbers.
- **BR-12 / FR-21 coach:** check for crisis language **before** any LLM call. On a crisis message,
  send no LLM call and return the crisis card. Messages are capped at 1000 characters and 30 per hour.
  Chat text is encrypted at rest (Fernet) and never logged. Context sent to the LLM never contains
  name, email or ids (NFR-PR1).
- **Never log** passwords, tokens, emails or chat text. The audit log uses a hashed user id.
- Tone: supportive and non-judgemental, with no streak or punishment language.

## ML workflow

- Change features or encoding only in `app/ml/schema.py`, and bump `SCHEMA_VERSION`. The registry
  refuses artifacts whose `feature_schema.json` doesn't match. After that, retrain.
- Change weak-label thresholds only in `training/labeling.py`, and bump `RULESET_VERSION`.
- Data: friction = Kaggle CSV + expert rules; productivity / focus = `data/survey_responses.csv`
  (anonymised coded survey answers, built by `training/survey.py` from the Google Forms export).
  Friction is deliberately NOT trained on the survey: its self-reported friction isn't learnable from
  check-in inputs (team decision 2026-12-07, evidence in `metrics.json` → `friction.survey_check`).
  Never commit raw survey exports (timestamps, free text); only the converter's output.
- **Retraining labels (closed test → next phase):** today's check-in may carry `yesterday`
  `{productivity, focus, friction}`, the student's own rating of yesterday. `record_outcome` stores it as
  `outcome` on **yesterday's** log, next to that day's inputs and `analysis` (prediction + `model_version`),
  so each rated log is one ground-truth training row. It is best-effort and never fails the check-in.
  `training/export_outcomes.py` exports only users with `retraining_consent`, keyed by `uid_hash`;
  its output (`data/app_outcomes*.csv`) is real student data and is git-ignored. Don't rename these
  fields or the export columns during the test period.
- Training writes `artifacts/<version>/`: `xgb_friction.json`, `rf_productivity.joblib`,
  `rf_focus.joblib`, `feature_schema.json`, `metrics.json` and `model_card.md`. `MODEL_DIR` selects
  the version. Artifacts are git-ignored, so regenerate them rather than committing them.
- The test split is locked before fitting, and preprocessing (assignment tertiles) is fitted on the
  train split only. Never tune on the test split.
- Known data limitations (see the model card): ~200 survey rows, so RF scores are modest (productivity
  CV macro-F1 ~0.49, focus ~0.37) and High is rare; Low Motivation vs Distraction can't be separated
  at the category level (`test_tc_m04` is a strict `xfail`). Report metrics honestly and don't claim
  otherwise. Tests assert "beats the majority baseline", not the SRS 0.75 target.

## Data changes (Firestore)

There are no migrations: documents are schemaless. When you add a field, readers must tolerate old
documents that lack it (`.get(key, default)`). Keep collection paths in `app/db/firestore.py` only.
Tests run against the emulators and wipe them after each test (`tests/conftest.py`). The tests use the
emulator project `demo-lifefriction`, so don't keep important local data there.

## Deployment (Render) and CI

- Production runs the Docker image from `Dockerfile` (build context = repo root). Training data is
  `data/Student-Productivity-data.csv`; `.dockerignore` is an allow-list. Models are trained during
  the image build, so none are committed.
- `render.yaml` deploys with `autoDeployTrigger: checksPass`, so `.github/workflows/ci.yml` must stay
  green. If you add a file the image needs, update the `.dockerignore` allow-list.
- `/api/health` returns 503 when models aren't loaded, which is Render's health check. Keep it cheap,
  with no Firestore calls.
- Production startup guards live in `Settings._production_guards` (tested in `tests/test_config.py`).
- Memory: one worker is about 260 MB, and the free plan has 512 MB. Don't add workers or load large
  objects per request.

## Rules for agents

- Don't modify `data/Student-Productivity-data.csv` (the original Kaggle dataset).
- Don't add dependencies without a clear reason (`uv add <pkg>`).
- Never commit or print a Firebase service-account key (`secrets/` is git-ignored).
- Add or extend tests in `tests/` for every business rule you touch. Put pure-logic tests in
  `test_rules.py`, model tests in `test_model.py`, and API flows in `test_flow.py` or `test_auth.py`.- Keep the API snake_case. The frontend converts it in one place.
- When you change an endpoint shape, update `README.md` and tell the user which frontend call sites
  are affected.
