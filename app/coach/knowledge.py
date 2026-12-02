"""Approved coaching techniques = the RAG knowledge base (SI-4).

Retrieval is a transparent tag/keyword scorer. To move to embedding-based RAG later, keep the
`retrieve()` signature and swap the implementation; callers don't change.
Content must be reviewed by the consulting psychologist before launch.
"""

from dataclasses import dataclass

from app.domain.enums import Friction


@dataclass(frozen=True)
class Technique:
    id: str
    title: str
    text: str
    frictions: frozenset[Friction]
    emotions: frozenset[str]
    keywords: tuple[str, ...]


KB: list[Technique] = [
    Technique(
        "box_breathing",
        "Box breathing",
        "Breathe in for 4 seconds, hold for 4, breathe out for 4, hold for 4. Repeat 4 times.",
        frozenset({Friction.COGNITIVE_OVERLOAD, Friction.FATIGUE}),
        frozenset({"stressed", "overwhelmed"}),
        ("breath", "calm", "panic", "anxious", "stress"),
    ),
    Technique(
        "grounding_54321",
        "5-4-3-2-1 grounding",
        "Name 5 things you can see, 4 you can touch, 3 you can hear, 2 you can smell and 1 you can taste.",
        frozenset({Friction.COGNITIVE_OVERLOAD}),
        frozenset({"overwhelmed", "stressed"}),
        ("overwhelm", "spiral", "racing", "panic"),
    ),
    Technique(
        "focus_sprint",
        "25 minute focus sprint",
        "Put your phone in another room, open only what you need, set a 25 minute timer, then take a 5 minute break.",
        frozenset({Friction.DISTRACTION}),
        frozenset({"neutral", "confused"}),
        ("focus", "distract", "phone", "concentrat", "scroll"),
    ),
    Technique(
        "task_breakdown",
        "Task breakdown",
        "Split the biggest task into 3 tiny steps. Write them down and do only step 1 right now.",
        frozenset({Friction.COGNITIVE_OVERLOAD, Friction.LOW_MOTIVATION}),
        frozenset({"overwhelmed", "confused"}),
        ("too much", "where to start", "big task", "assignment", "project", "stuck"),
    ),
    Technique(
        "two_minute_start",
        "Two-minute start",
        "Commit to just 2 minutes on the task. Starting is the hardest part; you can stop after 2 minutes.",
        frozenset({Friction.LOW_MOTIVATION, Friction.DISTRACTION}),
        frozenset({"unmotivated"}),
        ("motivat", "lazy", "start", "procrastinat"),
    ),
    Technique(
        "rest_reset",
        "Rest and reset",
        "Pick the one task that matters most today, move the rest to tomorrow, and plan to sleep 30 minutes earlier.",
        frozenset({Friction.FATIGUE}),
        frozenset({"burnt out"}),
        ("tired", "sleep", "exhaust", "fatigue", "energy"),
    ),
    Technique(
        "self_compassion",
        "Self-compassion reframe",
        "Talk to yourself the way you'd talk to a friend in the same situation. Progress, not perfection.",
        frozenset({Friction.LOW_MOTIVATION}),
        frozenset({"burnt out", "unmotivated", "stressed"}),
        ("fail", "useless", "behind", "guilty", "bad at"),
    ),
    Technique(
        "break_rhythm",
        "50/10 rhythm",
        "Study for 50 minutes, then take a real 10 minute break away from the screen.",
        frozenset({Friction.FATIGUE, Friction.DISTRACTION}),
        frozenset({"neutral"}),
        ("break", "long day", "hours"),
    ),
]


def retrieve(message: str, friction: Friction | None, emotion: str, k: int = 2) -> list[Technique]:
    msg = message.lower()

    def score(t: Technique) -> float:
        s = 2.0 * sum(1 for kw in t.keywords if kw in msg)
        s += 1.5 if friction in t.frictions else 0.0
        s += 1.0 if emotion in t.emotions else 0.0
        return s

    ranked = sorted(KB, key=score, reverse=True)
    return [t for t in ranked[:k] if score(t) > 0] or ranked[:1]
