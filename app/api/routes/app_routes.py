"""Authenticated app endpoints: profile, daily logs, dashboard, forecast, reports, scores,
habits, interventions, notifications, AI coach. Thin handlers; logic lives in app/services."""

from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, Query, status
from google.cloud.firestore import Query as FsQuery

from app.api.deps import CurrentUser
from app.coach import service as coach
from app.core.errors import not_found
from app.core.messages import MSG
from app.core.timeutil import local_today, utcnow
from app.db.firestore import day_id, logs_col, user_ref
from app.schemas.coach import ChatMessageOut, CoachMessageIn, CoachReplyOut
from app.schemas.habit import AddHabitIn, CatalogueHabitOut, CheckIn, HabitsOut
from app.schemas.log import DailyLogIn, DailyLogOut, OutcomePromptOut
from app.schemas.notification import ActedIn, MarkReadIn, NotificationOut
from app.schemas.profile import ProfileIn, ProfileOut
from app.services import habits as habit_service
from app.services import insights
from app.services import notifications as notif
from app.services.pipeline import mark_intervention, outcome_prompt, submit_log

router = APIRouter()


# ---------------- profile / onboarding (FR-05, FR-06) ----------------
@router.get("/profile", response_model=ProfileOut | None, tags=["profile"])
def get_profile(user: CurrentUser) -> dict | None:
    return user.profile


@router.put("/profile", response_model=ProfileOut, tags=["profile"])
def put_profile(body: ProfileIn, user: CurrentUser) -> dict:
    old = user.profile or {}
    profile: dict[str, Any] = {
        **body.model_dump(exclude={"commitment_accepted"}),
        "commitment_accepted": bool(old.get("commitment_accepted")) or body.commitment_accepted,
        "completed_at": old.get("completed_at"),
    }
    if profile["commitment_accepted"] and not profile["completed_at"]:
        profile["completed_at"] = utcnow()
    user_ref(user.uid).update({"profile": profile})
    return profile


# ---------------- daily logs (FR-07) ----------------
@router.post("/logs/daily", status_code=status.HTTP_201_CREATED, tags=["logs"])
def post_daily_log(body: DailyLogIn, user: CurrentUser) -> dict:
    """Saves today's check-in (overwrites a same-day log) and returns the refreshed dashboard."""
    submit_log(user, body)
    return insights.dashboard(user, retry_analysis=False)


@router.get("/logs/today", response_model=DailyLogOut | None, tags=["logs"])
def today_log(user: CurrentUser) -> dict | None:
    """Prefill for editing today's check-in (UC-05 alt 1a)."""
    snap = logs_col(user.uid).document(day_id(local_today(user.timezone))).get()
    return snap.to_dict() if snap.exists else None


@router.get("/logs/outcome-prompt", response_model=OutcomePromptOut, tags=["logs"])
def get_outcome_prompt(user: CurrentUser) -> dict:
    """Whether to ask "How did yesterday go?" in today's check-in (log_date is None if yesterday
    wasn't logged), plus any rating already given, for prefill. Answers go in POST logs/daily `yesterday`."""
    return outcome_prompt(user)


@router.get("/logs", response_model=list[DailyLogOut], tags=["logs"])
def list_logs(user: CurrentUser, limit: Annotated[int, Query(ge=1, le=366)] = 30) -> list[dict]:
    snaps = logs_col(user.uid).order_by("log_date", direction=FsQuery.DESCENDING).limit(limit).stream()
    return [s.to_dict() or {} for s in snaps]


# ---------------- dashboard / forecast / reports / scores ----------------
@router.get("/dashboard/current", tags=["dashboard"])
def dashboard(user: CurrentUser) -> dict:
    return insights.dashboard(user)


@router.get("/dashboard/forecast", tags=["dashboard"])
def forecast(user: CurrentUser) -> dict:
    return insights.forecast(user)


@router.get("/reports/weekly", tags=["dashboard"])
def weekly(user: CurrentUser, week_start: date | None = None) -> dict:
    return insights.weekly_report(user, week_start)


@router.get("/scores/consistency", tags=["scores"])
def consistency(user: CurrentUser, days: Annotated[int, Query(ge=1, le=365)] = 30) -> list[dict]:
    return insights.consistency_history(user, days)


@router.get("/scores/resistency", tags=["scores"])
def resistency(user: CurrentUser) -> dict:
    return {"resistency": habit_service.user_resistency(user)}


# ---------------- habits (FR-08, FR-24) ----------------
@router.get("/habits", response_model=HabitsOut, tags=["habits"])
def get_habits(user: CurrentUser) -> dict:
    return habit_service.list_habits(user)


@router.get("/habits/catalogue", response_model=list[CatalogueHabitOut], tags=["habits"])
def habit_catalogue(user: CurrentUser) -> list[dict]:
    return habit_service.catalogue(user)


@router.post("/habits", response_model=HabitsOut, status_code=status.HTTP_201_CREATED, tags=["habits"])
def add_habit(body: AddHabitIn, user: CurrentUser) -> dict:
    if body.habit_id is not None:
        habit_service.add_habit(user, body.habit_id)
    else:
        assert body.name is not None and body.kind is not None  # AddHabitIn guarantees it
        habit_service.add_own_habit(user, body.name, body.kind)
    return habit_service.list_habits(user)


@router.delete("/habits/{habit_id}", response_model=HabitsOut, tags=["habits"])
def remove_habit(habit_id: str, user: CurrentUser) -> dict:
    habit_service.remove_habit(user, habit_id)
    return habit_service.list_habits(user)


@router.put("/habits/{habit_id}/check", response_model=HabitsOut, tags=["habits"])
def check_habit(habit_id: str, body: CheckIn, user: CurrentUser) -> dict:
    habit_service.set_check(user, habit_id, body.status)
    return habit_service.list_habits(user)


# ---------------- interventions (FR-17 acted_on). id = the log date ----------------
@router.post("/interventions/{intervention_id}/acted", status_code=status.HTTP_204_NO_CONTENT, tags=["interventions"])
def intervention_acted(intervention_id: str, body: ActedIn, user: CurrentUser) -> None:
    try:
        date.fromisoformat(intervention_id)
    except ValueError:
        raise not_found() from None
    if not mark_intervention(user, intervention_id, body.acted_on):
        raise not_found()


# ---------------- notifications (CI-1) ----------------
@router.get("/notifications", response_model=list[NotificationOut], tags=["notifications"])
def list_notifications(user: CurrentUser) -> list[dict]:
    return notif.list_notifications(user)


@router.post("/notifications/read", status_code=status.HTTP_204_NO_CONTENT, tags=["notifications"])
def mark_read(body: MarkReadIn, user: CurrentUser) -> None:
    notif.mark_read(user, body.ids)


# ---------------- AI coach / Vent Mode (FR-20, FR-21) ----------------
@router.post("/coach/messages", response_model=CoachReplyOut, tags=["coach"])
def coach_message(body: CoachMessageIn, user: CurrentUser) -> dict:
    return coach.send_message(user, body.message, body.mode)


@router.get("/coach/messages", response_model=list[ChatMessageOut], tags=["coach"])
def coach_history(user: CurrentUser) -> list[dict]:
    return coach.history(user)


@router.delete("/coach/messages", status_code=status.HTTP_204_NO_CONTENT, tags=["coach"])
def coach_clear(user: CurrentUser) -> None:
    coach.clear(user)


@router.get("/coach/disclaimer", tags=["coach"])
def coach_disclaimer() -> dict:
    return {"disclaimer": MSG["COACH_DISCLAIMER"]}
