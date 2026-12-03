# LifeFriction API (backend)

FastAPI + **Firebase** (Auth for login, Firestore for data) + XGBoost / scikit-learn / SHAP.
Implements the SRS & SDS (Diagnose → Predict → Prescribe) for the LifeFriction Next.js app (separate repo).

## Quick start (local, with Firebase emulators)

Needs [uv](https://docs.astral.sh/uv/), the Firebase CLI (`npm i -g firebase-tools`) and Java 11+ (for the
Firestore emulator).

```bash
# terminal 1: local Firebase (Auth on :9099, Firestore on :8085, UI on :4000)
firebase emulators:start --only auth,firestore

# terminal 2
uv sync                                  # create .venv and install everything
cp .env.example .env                     # emulator settings are the defaults
uv run python -m training.train          # train v1 models into artifacts/v1 (~5 s)
uv run uvicorn app.main:app --reload     # http://localhost:8000/api/docs
```

| Command | Purpose |
|---|---|
| `uv run pytest` | all tests (needs the emulators running; ~1 min) |
| `uv run pytest tests/test_rules.py tests/test_model.py` | business rules + model tests only (no emulators) |
| `uv run python -m training.predict --examples` | **model prediction demo** (4 reference cases) |
| `uv run python -m training.predict --sleep 5 --stress High --workload Heavy --progress "Nothing started"` | predict any check-in |
| `uv run python -m training.train --tune` | retrain with 5-fold CV grid search |
| `uv run ruff check . && uv run ruff format --check .` | lint + format |

> On Windows, if the emulator was closed uncleanly and port 8085 stays busy, end the leftover `java.exe`.

## Using a real Firebase project

1. Firebase console → Authentication → enable **Email/Password**.
2. Firestore → create a database. Deploy the rules with
   `firebase deploy --only firestore:rules --project <id>`. The rules deny all browser access; only
   this API reads and writes.
3. Project settings → Service accounts → **Generate new private key**. Save it as
   `secrets/firebase-service-account.json` (git-ignored). **Never commit it or share it.**
4. In `.env`, remove the two `*_EMULATOR_HOST` lines and set
   `FIREBASE_PROJECT_ID=<id>` and `FIREBASE_CREDENTIALS=secrets/firebase-service-account.json`.

## Deploy on Render (Docker)

The repo ships a Render Blueprint ([`render.yaml`](render.yaml)) and a Dockerfile
([`Dockerfile`](Dockerfile)). The image trains the models during the build (same seed, same model) and
runs one uvicorn worker. Locally that process uses about 260 MB, so it fits the free plan's 512 MB.

**One-time setup**
1. Push the repo to GitHub. The **CI** workflow (`.github/workflows/ci.yml`) runs on every push and PR.
2. Render dashboard → **New → Blueprint** → choose this repo. Render reads `render.yaml` and asks for:
   - `FIREBASE_PROJECT_ID`: your Firebase project id.
   - `CORS_ORIGINS`: your frontend URL(s), comma-separated.
   - `LLM_API_KEY`, `CRISIS_HELPLINE`: optional, can be left empty.

   `CHAT_ENCRYPTION_KEY` is generated automatically. **Never change it**, or stored chats become unreadable.
3. Service → **Environment → Secret Files → Add file**: name it `firebase-service-account.json` and paste
   the service-account JSON. It is mounted at `/etc/secrets/firebase-service-account.json`.
4. Deploy. Check `https://<service>.onrender.com/api/health` (it should report `"status":"ok"`).

**After that:** every push to `main` runs CI. Render deploys **only if every CI
check passes** (`autoDeployTrigger: checksPass`), and only switches traffic once `/api/health` returns
200. A deploy without models, or with a broken Firebase config, never goes live.

| Pipeline step | Where | Fails when |
|---|---|---|
| Lint + format | CI `test` job | ruff finds issues |
| Train + 79 tests on Firebase emulators | CI `test` job | any test fails |
| Build image + health check | CI `docker` job | image doesn't build or models don't load |
| Deploy | Render | any CI check failed, or `/api/health` is not 200 |
| Startup guard | app | production without `FIREBASE_CREDENTIALS`, `CHAT_ENCRYPTION_KEY`, or with emulator vars |

Free-plan notes: the service sleeps after 15 min without traffic, and the first request then takes about
a minute. The filesystem is temporary, which is fine because all data is in Firestore.

## How login works

The browser signs up and logs in **with the Firebase SDK**. Firebase handles password hashing,
verification emails, password reset and throttling of repeated failures. Every API call then sends
`Authorization: Bearer <Firebase ID token>`. The API verifies the token, refuses unverified emails
(FR-01) and, on the first call, creates the student's profile in Firestore.
`GET /api/auth/me` returns the profile plus `next` (`onboarding` | `check_in` | `dashboard`).

## How a check-in flows (`POST /api/logs/daily`)

```
validate ─► save log in a transaction (never lost, NFR-R1; doc id = date ⇒ one log per day)
        ─► features (sleep avg, skipped days, low-mood streak, routine disruption, …)
        ─► XGBoost friction ─► RF productivity + RF focus ─► SHAP top driver / affector
        ─► habit auto-ticks ─► Consistency (habit strength) + Resistency
        ─► JITAI intervention ─► notifications ─► dashboard JSON
```
If the models are missing or fail, the log is still saved, the dashboard shows
"Insights are being prepared…" and the analysis is retried on later loads (max 3).

## Firestore layout

```
users/{uid}                       profile, settings, onboarding answers
users/{uid}/logs/{YYYY-MM-DD}     check-in + embedded features, analysis (+SHAP), scores, intervention
users/{uid}/habits/{code}         tracked habits (codes from the approved catalogue)
users/{uid}/habit_checks/{date}   {checks: {code: {status, source}}}
users/{uid}/chat/{id}             AI Coach messages (encrypted)
users/{uid}/notifications/{key}   in-app notifications
```

## Endpoints (all under `/api`, all need the Bearer token except `health` and `coach/disclaimer`)

**Frontend developers: start with [API-INTEGRATION.md](API-INTEGRATION.md)** (auth, flows, request
values, dashboard response). Live interactive docs: https://lifefriction-api.onrender.com/api/docs

| Area | Endpoints |
|---|---|
| Account | `GET/PATCH auth/me`, `POST auth/delete-account` (after re-entering the password) |
| Onboarding | `GET/PUT profile` |
| Check-in | `POST logs/daily` (returns the dashboard), `GET logs/today`, `GET logs` |
| Dashboard | `GET dashboard/current`, `GET dashboard/forecast`, `GET reports/weekly`, `GET scores/consistency`, `GET scores/resistency` |
| Habits | `GET habits`, `GET habits/catalogue`, `POST habits`, `DELETE habits/{code}`, `PUT habits/{code}/check` |
| JITAI | `POST interventions/{date}/acted` |
| Notifications | `GET notifications`, `POST notifications/read` |
| AI Coach | `POST/GET/DELETE coach/messages`, `GET coach/disclaimer` |
| Ops | `GET health` |

Errors are always `{code, message, errors?, request_id}`, and `message` is user-facing text from the
SRS message catalogue. JSON fields are snake_case. Send the browser's time zone once as `X-Timezone`.

## Models (v1)

Trained on [`data/Student-Productivity-data.csv`](data/Student-Productivity-data.csv) (public Kaggle
dataset). Kaggle numbers are discretised into the app's check-in categories so training and inference
match exactly (`app/ml/schema.py`). Results, limitations and versions are in
`artifacts/v1/model_card.md` and `metrics.json`. To train on other data (e.g. questionnaire
responses): `uv run python -m training.train --data responses.csv --out artifacts/v2 --tune`.
