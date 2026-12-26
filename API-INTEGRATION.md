# LifeFriction API: frontend integration guide

For the developer wiring the Next.js frontend to this API.

| | |
|---|---|
| **Base URL** | `https://lifefriction-api.onrender.com/api` |
| **Interactive docs (try every endpoint)** | https://lifefriction-api.onrender.com/api/docs |
| **OpenAPI schema (for codegen)** | https://lifefriction-api.onrender.com/api/openapi.json |
| **Health** | `GET /api/health` → `{"status":"ok","models":{"available":true,...}}` |

> **Free plan:** the server sleeps after 15 min idle. The first request after that takes about 1 minute.
> Show a loading state, and don't treat a slow first response as an error (use a ~90 s timeout).

---

## 1. Authentication (Firebase, already done in the frontend)

Login, sign-up, email verification and password reset stay in the browser with the Firebase SDK
(`src/lib/auth.ts`). The API never sees passwords. For every API call:

```ts
const token = await auth.currentUser!.getIdToken();   // auto-refreshes; valid 1 h
fetch(`${API}/dashboard/current`, {
  headers: {
    Authorization: `Bearer ${token}`,
    "X-Timezone": Intl.DateTimeFormat().resolvedOptions().timeZone,  // e.g. "Asia/Karachi"
    "Content-Type": "application/json",
  },
});
```

- **Always send `X-Timezone`.** "Today" is the student's local day.
- The user must have **verified their email**, or every call returns `403 email_not_verified`.
- The first `GET /auth/me` creates the student's profile in Firestore. There is no separate "register" call.
- On `401`, call `getIdToken(true)` once and retry. If it still fails, sign out and go to `/login`.

## 2. Errors (same shape everywhere)

```json
{ "code": "validation_error", "message": "<first field's message>",
  "errors": [{ "field": "sleep_hours", "message": "..." }], "request_id": "cf2c..." }
```

`message` is user-facing text from the SRS message catalogue, so show it as is. `errors` is present
only for validation failures, so map each `field` onto its form field. Validation errors are **400**, not 422.

| Status | `code` | What to do |
|---|---|---|
| 400 | `validation_error` | show `message`, plus `errors[]` under each field |
| 401 | `unauthorized` / `session_expired` | refresh the token once, else log out |
| 403 | `email_not_verified` | show the "verify your email" screen |
| 404 | `not_found` | |
| 429 | `chat_rate_limited` | coach: max 30 messages per hour; show `message` |
| 5xx | | generic error, offer a retry |

## 3. Screen flow and which call to make

```
login (Firebase) ─► GET /auth/me ─► next = "onboarding" ─► PUT /profile ─┐
                                   next = "check_in"   ─► POST /logs/daily ─► dashboard JSON (show it directly)
                                   next = "dashboard"  ─► GET /dashboard/current
```

Use `next` from `GET /auth/me` to decide where to send the user after login.

| Screen (frontend) | Calls |
|---|---|
| After login / app start | `GET /auth/me` |
| Onboarding | `PUT /profile` (once, at the end) |
| Daily check-in | `GET /logs/today` (prefill when editing) + `GET /logs/outcome-prompt` (show "How did yesterday go?") → `POST /logs/daily` |
| Dashboard | `GET /dashboard/current` |
| Forecast | `GET /dashboard/forecast` |
| Reports | `GET /reports/weekly?week_start=YYYY-MM-DD` (Monday, optional), `GET /scores/consistency?days=30`, `GET /logs?limit=30` |
| Habits | `GET /habits`, `GET /habits/catalogue`, `POST /habits`, `DELETE /habits/{id}`, `PUT /habits/{id}/check` |
| Intervention card ("I did it" / dismiss) | `POST /interventions/{id}/acted` |
| Notification bell | `GET /notifications`, `POST /notifications/read` |
| AI Coach / Vent Mode | `GET /coach/disclaimer` (no login needed), `GET/POST/DELETE /coach/messages` |
| Settings / profile | `PATCH /auth/me`, `POST /auth/delete-account` |

The frontend already marks each place with `// TODO(API): METHOD /path` (see `TODO.md`).

## 4. Request bodies (exact values; anything else gets a 400)

**Daily check-in:** `POST /logs/daily` → `201`, returns the **full dashboard JSON** (same as `GET /dashboard/current`)
```json
{ "sleep_hours": 6.5, "stress": "Medium", "workload": "Heavy", "mood": "Neutral", "progress": "Partially done" }
```
| Field | Allowed |
|---|---|
| `sleep_hours` | **4 to 10, in 0.5 steps** |
| `stress` | `Low` · `Medium` · `High` |
| `workload` | `Light` · `Moderate` · `Heavy` |
| `mood` | `Good` · `Neutral` · `Low` |
| `progress` | `Nothing started` · `Partially done` · `Most tasks done` |

One log per day: sending again the same day **overwrites** today's answers. Past days can't be edited.

**Optional: "How did yesterday go?" (retraining labels).** The student's own rating of yesterday is
the ground truth used to retrain the models later. Call `GET /logs/outcome-prompt`:
```json
{ "log_date": "2026-12-07", "outcome": null }
```
- `log_date: null` means yesterday has no check-in, so **hide the question** (there are no inputs to pair it with).
- `outcome` holds an earlier answer (`productivity`, `focus`, `friction`, `recorded_at`) for prefill.

Send the answers inside the normal check-in. Every question is optional, but don't send an empty `{}`:
```json
{ "sleep_hours": 6.5, "stress": "Medium", "workload": "Heavy", "mood": "Neutral", "progress": "Partially done",
  "yesterday": { "productivity": "Low", "focus": "Medium", "friction": "Fatigue" } }
```
| Field | Allowed |
|---|---|
| `yesterday.productivity`, `yesterday.focus` | `Low` · `Medium` · `High` |
| `yesterday.friction` | `Fatigue` · `Distraction` · `Low Motivation` · `Cognitive Overload` · `None` ("nothing really") |

The rating is stored on **yesterday's** log (next to that day's inputs and prediction) and appears as
`outcome` in `GET /logs`. Leaving a question out keeps its earlier answer. It never fails the check-in.

**Onboarding:** `PUT /profile`
```json
{ "behavior_types": ["tired", "distracted"], "friction_factors": ["tired", "other"],
  "other_factor": "Noisy hostel", "goals": ["Improve focus", "Sleep by 12"], "commitment_accepted": true }
```
- `behavior_types`: 1–2 of `distracted`, `overthinker`, `low-motivation`, `tired`, `last-minute`
- `friction_factors`: 1+ of `tired`, `distracted`, `confused`, `no-motivation`, `environment`, `other`.
  `other_factor` is required when `other` is chosen.
- `goals`: 1–5 strings, at most 200 characters each.

**Other bodies**
| Call | Body |
|---|---|
| `PATCH /auth/me` | any of `full_name`, `timezone`, `notifications_enabled`, `retraining_consent` |
| `POST /habits` | `{ "habit_id": "<id from /habits/catalogue>" }`, or the student's own habit: `{ "name": "Read for 20 minutes", "kind": "positive" }` (name up to 60 characters; max 5 positive, 5 negative) |
| `PUT /habits/{id}/check` | `{ "status": "done" }` for positive habits; `"resisted"` / `"fell"` for negative ones; `null` clears it |
| `POST /interventions/{id}/acted` | `{ "acted_on": true }` (`id` = `analysis.intervention.id`, which is the log date) → `204` |
| `POST /notifications/read` | `{ "ids": ["..."] }`; empty list = mark all read → `204` |
| `POST /coach/messages` | `{ "message": "max 1000 chars", "mode": "vent" }` |
| `POST /auth/delete-account` | no body. **Re-authenticate with the password first** (Firebase `reauthenticateWithCredential`), then sign the user out |

## 5. Main response: the dashboard

`GET /dashboard/current` (and the response of `POST /logs/daily`):

```jsonc
{
  "date": "2026-12-03",
  "has_log_today": true,
  "no_log_message": null,              // text to show when has_log_today = false
  "consistency": 15,                   // 0-100, never resets (no streak language!)
  "resistency": 50,                    // 0-100, or null = "not enough data yet"
  "total_logs": 1,
  "last_log": { "log_date": "...", "sleep_hours": 6.5, "stress": "Medium", "...": "..." },
  "analysis": {
    "status": "ok",                    // "ok" | "partial" | "unavailable"
    "message": null,                   // "Insights are being prepared…" when unavailable: show it and reload later
    "productivity": { "level": "Medium", "pct": 58, "probs": {...} },
    "focus":        { "level": "Low",    "pct": 34, "probs": {...} },
    "friction":     { "label": "Fatigue", "confidence": 0.81, "probs": {...} },
    "explanations": {
      "productivity": {
        "top_driver":   { "feature": "progress", "text": "Steady task progress" },   // may be null
        "top_affector": { "feature": "sleep_hours", "text": "Short sleep last night" }, // may be null
        "message": null                // text when neither stands out
      },
      "focus": { "...": "same shape" }
    },
    "procrastination": { "risk": "Medium", "signals": [...], "banner": null },  // banner text when High
    "warnings": ["..."],               // early-warning texts, show as a list
    "intervention": { "id": "2026-12-03", "title": "Lighten today's load", "message": "...",
                      "vent_mode": false, "acted_on": null },   // vent_mode=true → offer to open Vent Mode
    "suggestion": "..."                // study-time recommendation text
  },
  "trend_7d":    { "available": false, "message": "...", "points": [ { "label": "Mon", "productivity_pct": null, "focus_pct": null, "...": "..." } ] },
  "time_of_day": { "available": false, "message": "...", "buckets": [], "best_bucket": null },
  "patterns":    { "available": false, "message": "...", "items": [ { "text": "Better sleep tends to come with..." } ] }
}
```

**The rule for every block with `available: false`:** show its `message` (e.g. "Log 3 more days to
unlock…") instead of an empty chart. Points with `null` values in `trend_7d` are missing days, so
draw them as gaps rather than 0.

**Other dashboard-type responses**
- `GET /dashboard/forecast`: `{ available, message, date, assumed_inputs, productivity, focus, friction, explanations, consistency, resistency, warnings, procrastination_risk }`. When `available` is false (fewer than 3 logs), only `message` matters.
- `GET /reports/weekly`: `{ week_start, week_end, checkins, available, message, avg_productivity{pct,level}, avg_focus{pct,level}, best_day{date,label}, most_frequent_friction, consistency_change }`
- `GET /scores/consistency?days=30`: `[ { "date": "2026-12-03", "score": 15 } ]`
- `GET /scores/resistency`: `{ "resistency": 50 }` (or `null`)
- `GET /habits` (and every habit write): `{ positive: [Habit], negative: [Habit], resistency, ai_insight, max_per_kind }`,
  where Habit = `{ id, name, kind, description, icon, statement, today_status, today_source }`
- `POST /coach/messages`: `{ user_message, reply: { id, sender, mode, text, sent_at }, emotion, crisis, disclaimer, helpline }`.
  **If `crisis` is true, show the crisis card with `helpline`** instead of a normal chat bubble.
- `GET /notifications`: `[ { id, kind, title, body, href, created_at, read } ]`. `href` is the frontend route to open.

## 6. Things the frontend must change while wiring

1. **Sleep slider:** the frontend slider is 3–12 h, but the API accepts **4–10 h in 0.5 steps** (SRS FR-07).
   Change the slider, or the API will reject values outside that range.
2. **Scores:** delete the demo calculations in `src/lib/engine.ts` and show the API's `consistency` /
   `resistency` numbers as they are. The backend uses the SRS parameters, which differ from the demo's.
3. **JSON is snake_case.** Convert to camelCase in one place (`src/lib/api.ts`), not in every page.
4. Dates are `YYYY-MM-DD` strings and timestamps are ISO-8601 UTC.
5. Keep showing the coach disclaimer (`GET /coach/disclaimer`) on the Vent Mode screen.

## 7. Before going live

Add the deployed frontend URL to **`CORS_ORIGINS`** on Render (comma-separated, e.g.
`https://lifefriction.vercel.app,http://localhost:3000`), or the browser will block every call.
