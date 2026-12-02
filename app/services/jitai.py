"""JITAI rule engine (FR-17..FR-19, BR-08 / Table 3.4, Algorithm 7).

Rules are evaluated top to bottom; the first match is the primary intervention. Rules whose
inputs are unavailable (e.g. models not trained yet) are skipped, never treated as negative.

Deliberate ordering choice: the wellbeing rule (high stress + 3 low-mood days -> Vent Mode)
is checked FIRST so safety-related support is never hidden behind a friction rule. In Table 3.4
it is the last row, where it could never fire because every analysed log has a friction type.
"""

from collections.abc import Callable
from dataclasses import dataclass

from app.domain.enums import Friction, Level, RiskLevel, Stress, TimeBucket

RULESET_VERSION = "1.0"


@dataclass(frozen=True)
class JitaiInput:
    friction: Friction | None
    productivity: Level | None
    focus: Level | None
    procrastination_risk: RiskLevel
    stress_today: Stress
    consecutive_low_mood: int


@dataclass(frozen=True)
class Intervention:
    rule_id: str
    code: str
    title: str
    message: str
    vent_mode: bool = False
    send_alert: bool = False


@dataclass(frozen=True)
class _Rule:
    rule_id: str
    needs: tuple[str, ...]  # JitaiInput fields that must be non-None
    when: Callable[[JitaiInput], bool]
    then: Intervention


RULES: list[_Rule] = [
    _Rule(
        "R00-wellbeing",
        (),
        lambda i: i.stress_today == Stress.HIGH and i.consecutive_low_mood >= 3,
        Intervention(
            "R00-wellbeing",
            "vent_calming",
            "Let's take a calm breath together",
            "It's been a heavy few days. Try box breathing (in 4, hold 4, out 4, hold 4) and talk it "
            "through with your AI Coach whenever you're ready.",
            vent_mode=True,
        ),
    ),
    _Rule(
        "R01-fatigue-low",
        ("friction", "productivity"),
        lambda i: i.friction == Friction.FATIGUE and i.productivity == Level.LOW,
        Intervention(
            "R01-fatigue-low",
            "reduce_workload",
            "Lighten today's load",
            "Pick just one important task today and rest early tonight.",
        ),
    ),
    _Rule(
        "R02-fatigue",
        ("friction", "productivity"),
        lambda i: i.friction == Friction.FATIGUE,
        Intervention("R02-fatigue", "break", "Pace yourself", "Take a 10 minute break every 50 minutes."),
    ),
    _Rule(
        "R03-distraction",
        ("friction",),
        lambda i: i.friction == Friction.DISTRACTION and i.procrastination_risk != RiskLevel.HIGH,
        Intervention(
            "R03-distraction",
            "focus",
            "Try a focus sprint",
            "Try a short 20 to 25 min focus session with your phone in another room.",
        ),
    ),
    _Rule(
        "R04-distraction-risk",
        ("friction",),
        lambda i: i.friction == Friction.DISTRACTION,
        Intervention(
            "R04-distraction-risk",
            "focus_alert",
            "Start with the first page",
            "Set a 25 minute timer and start with the first page.",
            send_alert=True,
        ),
    ),
    _Rule(
        "R05-low-motivation",
        ("friction",),
        lambda i: i.friction == Friction.LOW_MOTIVATION,
        Intervention(
            "R05-low-motivation",
            "vent",
            "Want to talk it through?",
            "Want to talk it through? The AI Coach is here.",
            vent_mode=True,
        ),
    ),
    _Rule(
        "R06-overload",
        ("friction",),
        lambda i: i.friction == Friction.COGNITIVE_OVERLOAD,
        Intervention(
            "R06-overload",
            "breakdown",
            "Break it down",
            "Split your biggest task into 3 small steps and do only step 1.",
        ),
    ),
    _Rule(
        "R07-forecast-warning",
        ("productivity",),
        lambda i: i.productivity == Level.LOW and i.procrastination_risk == RiskLevel.HIGH,
        Intervention(
            "R07-forecast-warning",
            "warning",
            "Heads up for tomorrow",
            "Tomorrow may be a tough day. Tap to see one thing that could help.",
            send_alert=True,
        ),
    ),
]

FALLBACK = Intervention("R99-default", "nudge", "You're on track", "Nice work checking in. Keep your momentum going.")


def select_intervention(inp: JitaiInput) -> Intervention:
    for rule in RULES:
        if any(getattr(inp, n) is None for n in rule.needs):
            continue
        if rule.when(inp):
            return rule.then
    return FALLBACK


def should_alert(inp: JitaiInput, chosen: Intervention) -> bool:
    """FR-18: alert when productivity is Low and procrastination risk is High (or the rule asks for it)."""
    return chosen.send_alert or (inp.productivity == Level.LOW and inp.procrastination_risk == RiskLevel.HIGH)


DIFFICULTY = {
    Level.LOW: ("light", "Start with a light task such as revising notes."),
    Level.MEDIUM: ("moderate", "Pick a moderate task, like practice problems or a short assignment section."),
    Level.HIGH: ("challenging", "Your focus looks strong, tackle your most challenging task first."),
}


def study_recommendation(focus: Level | None, best_bucket: TimeBucket | None) -> dict | None:
    """FR-19: best study time bucket + task difficulty from predicted focus."""
    if focus is None:
        return None
    difficulty, text = DIFFICULTY[focus]
    if best_bucket is not None:
        text = f"{text} Your best study time is usually the {best_bucket.value.lower()}."
    return {"difficulty": difficulty, "best_time": best_bucket.value if best_bucket else None, "text": text}
