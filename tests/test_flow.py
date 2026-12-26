"""End-to-end pipeline on Firestore: onboarding -> check-in -> analysis -> dashboard/forecast/report; habits; coach."""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app.coach.providers import CoachUnavailable
from app.core.config import settings
from app.core.crypto import decrypt_text
from app.core.messages import MSG
from app.core.timeutil import local_today, utcnow
from app.db.firestore import User, chat_col, day_id, logs_col, user_ref
from app.services.pipeline import analyse_log
from tests.conftest import CHECKIN, make_user, needs_models


def _user(client: TestClient, h: dict[str, str]) -> User:
    uid = client.get("/api/auth/me", headers=h).json()["id"]
    return User.from_doc(uid, user_ref(uid).get().to_dict() or {})


def add_past_logs(client: TestClient, h: dict[str, str], days: int, **override: object) -> None:
    """Write logs for previous days directly (the API only accepts today) and analyse them."""
    user = _user(client, h)
    user_ref(user.uid).update({"created_at": utcnow() - timedelta(days=days + 1)})
    user.created_at = utcnow() - timedelta(days=days + 1)
    today = local_today(user.timezone)
    for i in range(days, 0, -1):
        d = today - timedelta(days=i)
        logs_col(user.uid).document(day_id(d)).set(
            {
                **CHECKIN,
                "sleep_hours": 7.0,
                **override,
                "log_date": day_id(d),
                "time_bucket": "Night",
                "local_minutes": 21 * 60,
                "created_at": utcnow(),
                "updated_at": utcnow(),
            }
        )
        analyse_log(user, d)


# ---------------- onboarding (FR-05, FR-06) ----------------
def test_onboarding_validation(client: TestClient) -> None:
    h = make_user(client, onboard=False)
    ok = {"behavior_types": ["distracted"], "friction_factors": ["tired"], "goals": ["Improve focus"]}
    cases = [
        ({"behavior_types": []}, MSG["MSG-09"]),
        ({"behavior_types": ["distracted", "tired", "overthinker"]}, MSG["MAX_BEHAVIOR_TYPES"]),
        ({"friction_factors": ["other"]}, MSG["OTHER_EMPTY"]),
        ({"goals": ["  "]}, MSG["NO_GOAL"]),
    ]
    for override, message in cases:
        r = client.put("/api/profile", headers=h, json={**ok, **override})
        assert r.status_code == 400 and r.json()["message"] == message, override
    r = client.put(
        "/api/profile", headers=h, json={**ok, "goals": ["Improve focus", "Pass my exams"], "commitment_accepted": True}
    )
    assert r.status_code == 200 and r.json()["goals"] == ["Improve focus", "Pass my exams"]
    assert r.json()["completed_at"] is not None
    assert client.get("/api/profile", headers=h).json()["commitment_accepted"] is True


def test_checkin_requires_onboarding(client: TestClient) -> None:
    h = make_user(client, onboard=False)
    r = client.post("/api/logs/daily", headers=h, json=CHECKIN)
    assert r.status_code == 409 and r.json()["code"] == "onboarding_required"


# ---------------- check-in validation + BR-01 ----------------
def test_checkin_validation(client: TestClient) -> None:
    h = make_user(client)
    r = client.post("/api/logs/daily", headers=h, json={k: v for k, v in CHECKIN.items() if k != "mood"})
    assert r.status_code == 400 and r.json()["message"] == MSG["MSG-10"]
    for bad in (3.5, 10.5, 7.3):
        r = client.post("/api/logs/daily", headers=h, json={**CHECKIN, "sleep_hours": bad})
        assert r.json()["message"] == MSG["SLEEP_RANGE"], bad
    assert client.post("/api/logs/daily", headers=h, json={**CHECKIN, "stress": "Extreme"}).status_code == 400


def test_same_day_resubmit_overwrites(client: TestClient, no_models: None) -> None:
    h = make_user(client)
    assert client.post("/api/logs/daily", headers=h, json=CHECKIN).status_code == 201
    assert client.post("/api/logs/daily", headers=h, json={**CHECKIN, "mood": "Good"}).status_code == 201
    logs = client.get("/api/logs", headers=h).json()
    assert len(logs) == 1 and logs[0]["mood"] == "Good"
    assert client.get("/api/logs/today", headers=h).json()["mood"] == "Good"


# ---------------- NFR-R1 / FR-12: models unavailable ----------------
def test_log_saved_when_models_unavailable(client: TestClient, no_models: None) -> None:
    h = make_user(client)
    body = client.post("/api/logs/daily", headers=h, json=CHECKIN).json()
    assert body["has_log_today"] is True
    assert body["analysis"]["status"] == "unavailable" and body["analysis"]["message"] == MSG["MSG-12"]
    assert body["analysis"]["intervention"]["code"] == "nudge"  # safe fallback
    assert body["consistency"] > 0
    uid = client.get("/api/auth/me", headers=h).json()["id"]
    today = day_id(local_today("Asia/Karachi"))

    def attempts() -> int:
        return logs_col(uid).document(today).get().to_dict()["analysis"]["attempts"]

    assert attempts() == 1
    for _ in range(4):  # lazy retry on dashboard load, capped at 3 attempts (NFR-R2)
        client.get("/api/dashboard/current", headers=h)
    assert attempts() == settings.max_analysis_attempts


# ---------------- full pipeline with real models ----------------
@needs_models
def test_full_pipeline_with_models(client: TestClient) -> None:
    h = make_user(client)
    add_past_logs(client, h, 8, sleep_hours=5.0, stress="High")
    r = client.post(
        "/api/logs/daily",
        headers=h,
        json={**CHECKIN, "sleep_hours": 4.5, "stress": "High", "workload": "Heavy", "progress": "Nothing started"},
    )
    assert r.status_code == 201, r.text
    a = r.json()["analysis"]
    assert a["status"] == "ok"
    assert a["friction"]["label"] in {"Fatigue", "Distraction", "Low Motivation", "Cognitive Overload"}
    assert abs(sum(a["friction"]["probs"].values()) - 1) < 1e-3  # FR-12 acceptance
    for target in ("productivity", "focus"):
        assert a[target]["level"] in {"Low", "Medium", "High"} and 0 <= a[target]["pct"] <= 100
        exp = a["explanations"][target]
        assert exp["ranked"] and (exp["top_driver"] or exp["top_affector"] or exp["message"])
    assert a["intervention"]["rule_id"].startswith("R")
    body = r.json()
    assert body["trend_7d"]["available"] and len(body["trend_7d"]["points"]) == 7
    assert body["time_of_day"]["available"] is True
    f = client.get("/api/dashboard/forecast", headers=h).json()
    assert f["available"] is True and 0 <= f["productivity"]["pct"] <= 100
    w = client.get("/api/reports/weekly", headers=h)
    assert w.status_code == 200
    day = a["intervention"]["id"]
    assert client.post(f"/api/interventions/{day}/acted", headers=h, json={"acted_on": True}).status_code == 204
    assert client.get("/api/dashboard/current", headers=h).json()["analysis"]["intervention"]["acted_on"] is True
    assert client.get("/api/notifications", headers=h).status_code == 200


def test_forecast_needs_three_logs(client: TestClient, no_models: None) -> None:
    h = make_user(client)
    client.post("/api/logs/daily", headers=h, json=CHECKIN)
    r = client.get("/api/dashboard/forecast", headers=h).json()
    assert r["available"] is False and r["message"] == MSG["MSG-13b"]


# ---------------- habits (FR-08, FR-24, BR-07) ----------------
def test_habit_limits_and_checks(client: TestClient) -> None:
    h = make_user(client)
    habits = client.get("/api/habits", headers=h).json()
    assert len(habits["positive"]) == 4 and len(habits["negative"]) == 4
    r = client.post("/api/habits", headers=h, json={"habit_id": "regular_breaks"})
    assert r.status_code == 201 and len(r.json()["positive"]) == 5
    r = client.post("/api/habits", headers=h, json={"habit_id": "regular_breaks"})
    assert r.json()["message"] == MSG["HABIT_ALREADY_TRACKED"]
    assert client.post("/api/habits", headers=h, json={"habit_id": "nope"}).status_code == 404

    r = client.put("/api/habits/late_phone/check", headers=h, json={"status": "done"})
    assert r.status_code == 400  # negative habits are resisted/fell, not done
    r = client.put("/api/habits/late_phone/check", headers=h, json={"status": "resisted"})
    assert r.json()["resistency"] == 100
    r = client.put("/api/habits/late_phone/check", headers=h, json={"status": None})
    assert r.json()["resistency"] is None  # unrecorded => no fabricated score

    negatives = [x["id"] for x in client.get("/api/habits", headers=h).json()["negative"]]
    for code in negatives[:-1]:
        assert client.delete(f"/api/habits/{code}", headers=h).status_code == 200
    r = client.delete(f"/api/habits/{negatives[-1]}", headers=h)
    assert r.json()["message"] == MSG["KEEP_ONE_NEGATIVE"]
    r = client.post("/api/habits", headers=h, json={"habit_id": negatives[0]})  # re-adding keeps history
    assert r.status_code == 201


def test_habit_limit_of_five(client: TestClient) -> None:
    h = make_user(client)
    client.post("/api/habits", headers=h, json={"habit_id": "skipping_breaks"})  # 5th negative
    client.delete("/api/habits/late_phone", headers=h)
    client.post("/api/habits", headers=h, json={"habit_id": "late_phone"})
    assert len(client.get("/api/habits", headers=h).json()["negative"]) == 5


def test_own_habits(client: TestClient, no_models: None) -> None:
    h = make_user(client)
    add = lambda name, kind: client.post("/api/habits", headers=h, json={"name": name, "kind": kind})  # noqa: E731

    r = add("  Read for   20 minutes ", "positive")
    assert r.status_code == 201, r.text
    own = r.json()["positive"][-1]
    assert own["name"] == "Read for 20 minutes" and own["kind"] == "positive"
    assert add("read for 20 MINUTES", "positive").json()["code"] == "habit_already_tracked"
    assert add("One more", "positive").json()["message"] == MSG["MSG-14"]  # own habits count towards the 5

    # Ticked, removed and re-added like any other habit.
    r = client.put(f"/api/habits/{own['id']}/check", headers=h, json={"status": "done"})
    assert r.json()["positive"][-1]["today_status"] == "done"
    assert client.post("/api/logs/daily", headers=h, json=CHECKIN).status_code in (200, 201)
    assert len(client.delete(f"/api/habits/{own['id']}", headers=h).json()["positive"]) == 4
    assert add("Read for 20 minutes", "positive").json()["positive"][-1]["id"] == own["id"]

    # An own negative habit counts towards Resistency, also after it is removed.
    bad = add("Scrolling in bed", "negative").json()["negative"][-1]
    r = client.put(f"/api/habits/{bad['id']}/check", headers=h, json={"status": "resisted"})
    before = r.json()["resistency"]
    assert before is not None
    assert client.delete(f"/api/habits/{bad['id']}", headers=h).json()["resistency"] == before


def test_own_habit_validation(client: TestClient) -> None:
    h = make_user(client)
    client.delete("/api/habits/morning_study", headers=h)
    post = lambda body: client.post("/api/habits", headers=h, json=body)  # noqa: E731
    assert post({"name": "   ", "kind": "positive"}).json()["message"] == MSG["HABIT_NAME_EMPTY"]
    assert post({"name": "x" * 61, "kind": "positive"}).json()["message"] == MSG["HABIT_NAME_TOO_LONG"]
    for bad in ({}, {"name": "Read"}, {"name": "Read", "kind": "other"}, {"habit_id": "late_phone", "name": "Read"}):
        assert post(bad).json()["code"] == "validation_error"
    # Typing the name of a suggested habit tracks the suggested one instead of a copy.
    assert "morning_study" in [
        x["id"] for x in post({"name": "morning study sessions", "kind": "positive"}).json()["positive"]
    ]
    # Private to the student who wrote it.
    own = post({"name": "Read", "kind": "positive"}).json()["positive"][-1]["id"]
    other = make_user(client, "other@example.com")
    assert client.put(f"/api/habits/{own}/check", headers=other, json={"status": "done"}).status_code == 404


def test_inference_rule_does_not_override_user_tick(client: TestClient, no_models: None) -> None:
    h = make_user(client)
    client.post("/api/logs/daily", headers=h, json={**CHECKIN, "sleep_hours": 8})
    low_sleep = next(x for x in client.get("/api/habits", headers=h).json()["negative"] if x["id"] == "low_sleep")
    assert (low_sleep["today_status"], low_sleep["today_source"]) == ("resisted", "auto")
    client.put("/api/habits/low_sleep/check", headers=h, json={"status": "fell"})
    client.post("/api/logs/daily", headers=h, json={**CHECKIN, "sleep_hours": 9})
    low_sleep = next(x for x in client.get("/api/habits", headers=h).json()["negative"] if x["id"] == "low_sleep")
    assert (low_sleep["today_status"], low_sleep["today_source"]) == ("fell", "user")


# ---------------- AI coach (FR-20, FR-21, BR-12, NFR-S3) ----------------
def test_coach_crisis_skips_llm(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    h = make_user(client)

    def boom(*a: object, **k: object) -> None:
        raise AssertionError("provider must not be called for crisis messages")

    monkeypatch.setattr("app.coach.service.get_provider", boom)
    r = client.post("/api/coach/messages", headers=h, json={"message": "I want to die, there's no reason to live"})
    assert r.status_code == 200
    assert r.json()["crisis"] is True and r.json()["reply"]["text"] == MSG["CRISIS_CARD"]
    assert r.json()["disclaimer"] == MSG["COACH_DISCLAIMER"]


def test_coach_reply_is_encrypted_at_rest(client: TestClient) -> None:
    h = make_user(client)
    r = client.post("/api/coach/messages", headers=h, json={"message": "I feel so overwhelmed with exams"})
    assert r.status_code == 200 and r.json()["emotion"] == "overwhelmed"
    uid = client.get("/api/auth/me", headers=h).json()["id"]
    raw = [s.to_dict()["content_enc"] for s in chat_col(uid).stream()]
    assert len(raw) == 2 and all(b"overwhelmed" not in blob for blob in raw)
    assert any(decrypt_text(b) == "I feel so overwhelmed with exams" for b in raw)
    hist = client.get("/api/coach/messages", headers=h).json()
    assert [m["sender"] for m in hist] == ["user", "coach"]
    assert client.delete("/api/coach/messages", headers=h).status_code == 204
    assert client.get("/api/coach/messages", headers=h).json() == []


def test_coach_limits_and_unavailable(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    h = make_user(client)
    r = client.post("/api/coach/messages", headers=h, json={"message": "x" * 1001})
    assert r.json()["message"] == MSG["MSG_TOO_LONG"]

    class Down:
        def reply(self, *a: object, **k: object) -> str:
            raise CoachUnavailable()

    with monkeypatch.context() as m:
        m.setattr("app.coach.service.get_provider", lambda: Down())
        r = client.post("/api/coach/messages", headers=h, json={"message": "help me focus"})
        assert r.status_code == 503 and r.json()["message"] == MSG["MSG-15"]

    monkeypatch.setattr(settings, "chat_max_per_hour", 2)
    for _ in range(2):
        assert client.post("/api/coach/messages", headers=h, json={"message": "hi"}).status_code == 200
    r = client.post("/api/coach/messages", headers=h, json={"message": "hi"})
    assert r.status_code == 429 and r.json()["message"] == MSG["CHAT_RATE_LIMIT"]


def test_notifications_mark_read(client: TestClient, no_models: None) -> None:
    h = make_user(client)
    client.post("/api/logs/daily", headers=h, json={**CHECKIN, "stress": "High", "mood": "Low"})
    uid = client.get("/api/auth/me", headers=h).json()["id"]
    from app.domain.enums import NotificationKind
    from app.services import notifications as notif

    notif.create_once(
        User.from_doc(uid, user_ref(uid).get().to_dict() or {}), NotificationKind.ALERT, "k1", "t", "b", "/x"
    )
    items = client.get("/api/notifications", headers=h).json()
    assert any(n["id"] == "k1" and not n["read"] for n in items)
    assert client.post("/api/notifications/read", headers=h, json={"ids": ["k1", "missing"]}).status_code == 204
    assert next(n for n in client.get("/api/notifications", headers=h).json() if n["id"] == "k1")["read"] is True


# ---------------- retraining labels (next-day self-report) ----------------
def test_yesterday_rating_is_stored_on_yesterdays_log(client: TestClient, no_models: None) -> None:
    h = make_user(client)
    # no log yesterday -> no question, and a rating sent anyway is dropped (nothing to pair it with)
    assert client.get("/api/logs/outcome-prompt", headers=h).json() == {"log_date": None, "outcome": None}
    r = client.post("/api/logs/daily", headers=h, json={**CHECKIN, "yesterday": {"productivity": "High"}})
    assert r.status_code == 201
    assert len(client.get("/api/logs", headers=h).json()) == 1

    h = make_user(client, "second@example.com")
    add_past_logs(client, h, 1)
    yesterday = day_id(local_today("Asia/Karachi") - timedelta(days=1))
    assert client.get("/api/logs/outcome-prompt", headers=h).json() == {"log_date": yesterday, "outcome": None}

    rating = {"productivity": "Low", "focus": "Medium", "friction": "Fatigue"}
    assert client.post("/api/logs/daily", headers=h, json={**CHECKIN, "yesterday": rating}).status_code == 201
    stored = client.get("/api/logs/outcome-prompt", headers=h).json()["outcome"]
    assert {k: stored[k] for k in rating} == rating and stored["recorded_at"]
    logs = {lg["log_date"]: lg for lg in client.get("/api/logs", headers=h).json()}
    assert logs[yesterday]["outcome"]["friction"] == "Fatigue"
    assert logs[day_id(local_today("Asia/Karachi"))]["outcome"] is None  # today isn't rated until tomorrow

    # editing today's check-in: without `yesterday` the rating is kept; a partial answer updates only that field
    client.post("/api/logs/daily", headers=h, json=CHECKIN)
    client.post("/api/logs/daily", headers=h, json={**CHECKIN, "yesterday": {"friction": "None"}})
    stored = client.get("/api/logs/outcome-prompt", headers=h).json()["outcome"]
    assert stored["productivity"] == "Low" and stored["friction"] == "None"


def test_yesterday_rating_validation(client: TestClient) -> None:
    h = make_user(client)
    r = client.post("/api/logs/daily", headers=h, json={**CHECKIN, "yesterday": {}})
    assert r.status_code == 400 and r.json()["message"] == MSG["OUTCOME_EMPTY"]
    r = client.post("/api/logs/daily", headers=h, json={**CHECKIN, "yesterday": {"focus": "Great"}})
    assert r.status_code == 400


@needs_models
def test_export_outcomes_only_consenting_students(client: TestClient) -> None:
    from app.services.users import uid_hash
    from training.export_outcomes import collect_rows

    h = make_user(client)
    add_past_logs(client, h, 2)
    client.post("/api/logs/daily", headers=h, json={**CHECKIN, "yesterday": {"productivity": "High"}})
    no_consent = make_user(client, "second@example.com")
    add_past_logs(client, no_consent, 1)
    assert list(collect_rows()) == []  # nobody has consented yet

    assert client.patch("/api/auth/me", headers=h, json={"retraining_consent": True}).status_code == 200
    rows = list(collect_rows())
    uid = client.get("/api/auth/me", headers=h).json()["id"]
    assert len(rows) == 3 and {r["participant"] for r in rows} == {uid_hash(uid)}
    assert [r["day_index"] for r in rows] == [0, 1, 2]
    assert all(r["predicted_friction"] and r["model_version"] for r in rows)
    (rated,) = list(collect_rows(labelled_only=True))
    assert rated["label_productivity"] == "High" and rated["label_focus"] is None
    assert rated["predicted_productivity"] in {"Low", "Medium", "High"}
    assert "student@example.com" not in str(rows) and uid not in str(rows)


@needs_models
def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["models"]["available"] is True


def test_health_is_503_without_models(client: TestClient, no_models: None) -> None:
    """Render's health check must fail when models are missing, so a broken deploy never goes live."""
    r = client.get("/api/health")
    assert r.status_code == 503 and r.json()["status"] == "degraded"
