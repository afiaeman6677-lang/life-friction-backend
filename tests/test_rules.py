"""Unit tests for pure business rules: BR-05, BR-06, BR-14, BR-15, BR-16, BR-08, labelling, encoding."""

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from app.core.timeutil import local_now, time_bucket
from app.db.firestore import LogDoc
from app.domain.enums import (
    Friction,
    HabitKind,
    HabitStatus,
    Level,
    Mood,
    Progress,
    RiskLevel,
    Stress,
    TimeBucket,
    Workload,
    level_from_score,
)
from app.ml.schema import Discretizer, encode_base, encode_rf
from app.services.features import LogPoint, circular_medoid, compute_features
from app.services.jitai import FALLBACK, JitaiInput, select_intervention, should_alert
from app.services.scores import (
    HabitObservation,
    consistency_series,
    hs_step,
    resistency_score,
)
from training.labeling import generate_friction_labels

D0 = date(2026, 11, 1)


# ---------------- BR-05 Consistency ----------------
def test_consistency_matches_srs_examples() -> None:
    assert round(hs_step(0.74, True, 0.025, 0.15) * 100) == 76  # logging moves 74 -> 76
    assert round((0.74 - hs_step(0.74, False, 0.025, 0.15)) * 100, 1) == pytest.approx(1.9, abs=0.1)  # ~2 lost


def test_consistency_never_resets_and_today_not_penalised() -> None:
    logged = [D0 + timedelta(days=i) for i in range(10)]
    s = consistency_series(logged, D0, D0 + timedelta(days=12))
    assert len(s) == 12  # day 12 (today) not logged => not processed yet
    assert s[-1].score < s[9].score and s[-1].score > 0
    s_today = consistency_series([*logged, D0 + timedelta(days=12)], D0, D0 + timedelta(days=12))
    assert len(s_today) == 13 and s_today[-1].score > s[-1].score


# ---------------- BR-06 Resistency ----------------
def test_resistency_excludes_unrecorded_and_positive() -> None:
    obs = (
        [HabitObservation(HabitKind.NEGATIVE, HabitStatus.RESISTED)] * 20
        + [HabitObservation(HabitKind.NEGATIVE, HabitStatus.FELL)] * 10
        + [HabitObservation(HabitKind.POSITIVE, HabitStatus.FELL)] * 5
    )
    assert resistency_score(obs) == 67  # core logic doc example: 20 / 30
    assert resistency_score([]) is None
    assert resistency_score([HabitObservation(HabitKind.POSITIVE, HabitStatus.DONE)]) is None


# ---------------- BR-14 time buckets, BR-04 levels ----------------
@pytest.mark.parametrize(
    ("hour", "bucket"),
    [
        (5, TimeBucket.MORNING),
        (9, TimeBucket.MORNING),
        (12, TimeBucket.AFTERNOON),
        (17, TimeBucket.AFTERNOON),
        (18, TimeBucket.NIGHT),
        (22, TimeBucket.NIGHT),
        (4, TimeBucket.NIGHT),
    ],
)
def test_time_buckets(hour: int, bucket: TimeBucket) -> None:
    assert time_bucket(datetime(2026, 1, 1, hour, 30)) == bucket


def test_time_bucket_uses_student_timezone() -> None:
    utc = datetime(2026, 1, 1, 4, 12, tzinfo=UTC)  # 09:12 in Karachi (UTC+5)
    assert time_bucket(local_now("Asia/Karachi", utc)) == TimeBucket.MORNING


@pytest.mark.parametrize(
    ("score", "lvl"),
    [(0, Level.LOW), (40, Level.LOW), (41, Level.MEDIUM), (70, Level.MEDIUM), (71, Level.HIGH), (100, Level.HIGH)],
)
def test_level_bands(score: int, lvl: Level) -> None:
    # An old log whose stored label disagrees with its score is read with the right level.
    old = LogDoc(date(2026, 12, 1), {"analysis": {"focus": {"level": "stale", "pct": score}}})
    assert old.target("focus")["level"] == lvl.value
    assert level_from_score(score) == lvl


# ---------------- FR-10 / BR-15 / BR-16 features ----------------
def lp(
    day: int,
    *,
    mood: Mood = Mood.NEUTRAL,
    progress: Progress = Progress.PARTIAL,
    workload: Workload = Workload.MODERATE,
    minutes: int = 20 * 60,
    sleep: float = 7,
) -> LogPoint:
    return LogPoint(D0 + timedelta(days=day), sleep, mood, workload, progress, minutes)


def test_skipped_days_ignore_days_before_account() -> None:
    today = D0 + timedelta(days=10)
    f = compute_features([lp(10)], today, eligible_from=D0 + timedelta(days=8))
    assert f.skipped_log_days == 2  # only days 8 and 9 count


def test_consecutive_counts_break_on_gap() -> None:
    hist = [lp(1, mood=Mood.LOW), lp(3, mood=Mood.LOW), lp(4, mood=Mood.LOW), lp(5, mood=Mood.LOW)]
    f = compute_features(hist, D0 + timedelta(days=5), D0)
    assert f.consecutive_low_mood == 3


def test_routine_disruption_handles_midnight() -> None:
    prior = [lp(i, minutes=23 * 60 + 30) for i in range(5)] + [lp(5, minutes=10)]  # 00:10 vs usual 23:30
    f = compute_features(prior, D0 + timedelta(days=5), D0)
    assert f.routine_disruption_flag is False
    late = [lp(i, minutes=9 * 60) for i in range(5)] + [lp(5, minutes=22 * 60)]
    assert compute_features(late, D0 + timedelta(days=5), D0).routine_disruption_flag is True
    assert circular_medoid([1430, 10, 20]) in (1430, 10, 20)


def test_routine_disruption_needs_five_prior_logs() -> None:
    hist = [lp(i) for i in range(4)] + [lp(4, minutes=8 * 60)]
    assert compute_features(hist, D0 + timedelta(days=4), D0).routine_disruption_flag is None


def test_procrastination_risk_levels() -> None:
    today = D0 + timedelta(days=10)
    # skipped >= 2 (days 4-9 missing) + repeated_not_started + workload_high_progress_low => High
    hist = [lp(i, progress=Progress.NOTHING) for i in range(3)] + [
        lp(10, progress=Progress.NOTHING, workload=Workload.HEAVY)
    ]
    f = compute_features(hist, today, D0)
    assert f.procrastination_risk == RiskLevel.HIGH
    assert {"skipped_logs", "repeated_not_started", "workload_high_progress_low"} <= set(f.active_risk_signals)
    calm = [lp(i, progress=Progress.MOST) for i in range(11)]
    assert compute_features(calm, today, D0).procrastination_risk == RiskLevel.LOW


# ---------------- BR-08 JITAI decision table ----------------
def inp(
    friction: Friction | None,
    prod: Level | None = Level.MEDIUM,
    risk: RiskLevel = RiskLevel.LOW,
    stress: Stress = Stress.MEDIUM,
    low_mood: int = 0,
) -> JitaiInput:
    return JitaiInput(friction, prod, Level.MEDIUM, risk, stress, low_mood)


@pytest.mark.parametrize(
    ("i", "code"),
    [
        (inp(Friction.FATIGUE, Level.LOW), "reduce_workload"),
        (inp(Friction.FATIGUE, Level.HIGH), "break"),
        (inp(Friction.DISTRACTION, risk=RiskLevel.MEDIUM), "focus"),
        (inp(Friction.DISTRACTION, risk=RiskLevel.HIGH), "focus_alert"),
        (inp(Friction.LOW_MOTIVATION), "vent"),
        (inp(Friction.COGNITIVE_OVERLOAD), "breakdown"),
        (inp(None, Level.LOW, RiskLevel.HIGH), "warning"),
        (inp(Friction.FATIGUE, stress=Stress.HIGH, low_mood=3), "vent_calming"),
        (inp(None, None), FALLBACK.code),
    ],
)
def test_jitai_table(i: JitaiInput, code: str) -> None:
    assert select_intervention(i).code == code


def test_alert_rule() -> None:
    i = inp(Friction.COGNITIVE_OVERLOAD, Level.LOW, RiskLevel.HIGH)
    assert should_alert(i, select_intervention(i)) is True
    assert (
        should_alert(inp(Friction.COGNITIVE_OVERLOAD), select_intervention(inp(Friction.COGNITIVE_OVERLOAD))) is False
    )


# ---------------- labelling + encoding ----------------
def test_weak_labels_match_training_doc_examples() -> None:
    df = pd.DataFrame(
        {
            "sleep_hours": [3.6, 5.1, 7.2, 8.0],
            "stress_level": [10, 9, 2, 5],
            "study_hours_per_day": [2.1, 5.5, 0.8, 4.0],
            "assignments_completed": [2, 2, 1, 10],
        }
    )
    assert list(generate_friction_labels(df)) == ["Fatigue", "Cognitive Overload", "Low Motivation", None]


def test_discretizer_and_encoding_are_consistent() -> None:
    d = Discretizer(progress_cuts=(6, 13))
    assert (d.stress(3), d.stress(4), d.stress(8)) == (Stress.LOW, Stress.MEDIUM, Stress.HIGH)
    assert (d.workload(1.9), d.workload(5), d.workload(5.1)) == (Workload.LIGHT, Workload.MODERATE, Workload.HEAVY)
    assert (d.progress(6), d.progress(13), d.progress(14)) == (Progress.NOTHING, Progress.PARTIAL, Progress.MOST)
    assert d.sleep(3.0) == 4.0 and d.sleep(11) == 10.0
    base = encode_base(7, Stress.HIGH, Workload.LIGHT, Progress.MOST)
    assert base == [7.0, 2.0, 0.0, 2.0]
    # [sleep, stress, workload, progress, mood, one-hot friction]
    assert encode_rf(base, Mood.GOOD, Friction.DISTRACTION) == [7.0, 2.0, 0.0, 2.0, 2.0, 0.0, 1.0, 0.0, 0.0]
    assert encode_rf(base, Mood.LOW, Friction.FATIGUE)[4:6] == [0.0, 1.0]
    assert Discretizer.from_dict(d.to_dict()) == d


def test_survey_conversion_maps_answers_to_app_values() -> None:
    """training/survey.py: Google Forms answers -> the exact check-in values; no free text, dedupe."""
    import pandas as pd

    from training.survey import COLUMNS, convert

    def row(sleep: str, stress: str, first: str, prod: str | float) -> dict:
        return {
            "Timestamp": "1/1/2026",
            "4. On a normal night, how many hours do you sleep?": sleep,
            "6. How stressed do you usually feel on study days?": stress,
            "7. How is your mood usually on study days?": "Not so good",
            "8. How heavy is your study workload usually?": "Heavy",
            "9. When you plan to study, how much of it do you usually get done?": "None of it",
            "15. When your studying starts going badly, what usually happens FIRST?": first,
            "16.Overall, how productive are your study days?": prod,
            "17. How well can you usually focus when you study?": "High",
            "31. What is the biggest thing that makes it hard for you to be productive?": "free text",
        }

    four_five = "4" + chr(0x2013) + "5 hours"  # Google Forms writes an en dash
    raw = pd.DataFrame(
        [
            row(four_five, "A lot of stress", "I keep putting it off", "Low"),
            row(four_five, "A lot of stress", "I keep putting it off", "Low"),  # double submit
            row("Less than 4 hours", "Some stress", "nothing", float("nan")),
            row("More than 9 hours", "Not much stress", "I get tired or mentally drained", "High"),
        ]
    )
    out, stats = convert(raw)
    assert list(out.columns) == COLUMNS  # timestamp and free text never leave the converter
    assert stats["duplicates_dropped"] == 1 and stats["rows"] == 3
    assert out.sleep_hours.tolist() == [4.5, 4.0, 9.5]  # values the 4-10 h slider can produce
    assert out.iloc[0][["stress", "workload", "progress", "mood"]].tolist() == [
        "High",
        "Heavy",
        "Nothing started",
        "Low",
    ]
    assert out.friction_self.tolist()[0] == "Low Motivation" and pd.isna(out.friction_self.tolist()[1])
    assert pd.isna(out.productivity.tolist()[1]) and out.focus.tolist() == ["High"] * 3
