"""Crisis detection + emotion labelling (FR-21, BR-12). Runs BEFORE any LLM call.

Keyword-based on purpose: transparent, testable and errs on the side of showing the crisis card.
The phrase list must be reviewed with the consulting psychologist (risk R-05).
"""

import re

CRISIS_PATTERNS = [
    r"\bsuicid\w*",
    r"\bkill (my ?self|me)\b",
    r"\bend (my|it) (life|all)\b",
    r"\bend it all\b",
    r"\b(want|wanna|wish) (to )?die\b",
    r"\bbetter off dead\b",
    r"\bno reason to (live|go on)\b",
    r"\bself[- ]?harm\w*",
    r"\b(hurt|cut|harm)(ing)? my ?self\b",
    r"\boverdos\w*",
    r"\bdon'?t want to (be alive|live|exist)\b",
]
_CRISIS = re.compile("|".join(CRISIS_PATTERNS), re.IGNORECASE)

# Order = priority when several match.
EMOTIONS: list[tuple[str, list[str]]] = [
    ("burnt out", ["burnt out", "burned out", "burnout", "exhausted", "drained", "can't anymore", "no energy"]),
    ("overwhelmed", ["overwhelm", "too much", "can't cope", "drowning", "so much to do", "falling behind"]),
    ("stressed", ["stress", "anxious", "anxiety", "panic", "pressure", "nervous", "worried", "exam"]),
    (
        "unmotivated",
        ["unmotivated", "no motivation", "lazy", "can't start", "cant start", "procrastinat", "don't care"],
    ),
    ("confused", ["confused", "don't know what", "dont know what", "lost", "stuck", "no idea"]),
    ("positive", ["good", "great", "happy", "proud", "better", "productive", "finished", "did it"]),
]


def is_crisis(text: str) -> bool:
    return bool(_CRISIS.search(text))


def emotion_label(text: str) -> str:
    t = text.lower()
    for label, keywords in EMOTIONS:
        if any(k in t for k in keywords):
            return label
    return "neutral"
