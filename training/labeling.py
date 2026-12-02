"""Weak friction labels for the Kaggle cold-start dataset (CON-4, Table 4.9, Algorithm 3 steps 5-7).

!! PENDING PSYCHOLOGIST VALIDATION !!
The numeric thresholds below turn the qualitative rules of Table 4.9 ("low", "very high", ...)
into code. They are a starting point and must be confirmed with the consulting psychologist.
Change them HERE only, and bump RULESET_VERSION so the model card records which rules were used.

Labels are generated from the RAW Kaggle numbers, while the models are trained on the
discretised check-in categories (app/ml/schema.py). So XGBoost has to learn the rules from
coarser inputs; it does not simply copy them (viva answer: "why not just use the rules?").
These are weak labels, not verified ground truth (Section 6, Data Provenance).
"""

import numpy as np
import pandas as pd

from app.domain.enums import Friction

RULESET_VERSION = "1.0-draft"

THRESHOLDS = {
    "sleep_low": 5.5,  # hours, below => "low"
    "sleep_normal": (6.0, 9.0),  # inclusive range => "normal"
    "stress_low": 3,  # 1-10 scale, <= => "low"
    "stress_high": 8,  # >= => "high"
    "stress_very_high": 9,  # >= => "very high"
    "study_low": 2.0,  # hours/day, < => "low"
    "study_very_low": 1.5,  # < => "very low"
    "study_high": 5.0,  # > => "high"
    "assign_low": 6,  # assignments_completed <= => "low" (lower tertile)
    "assign_very_low": 4,  # <= => "very low"
}

# Priority order matters where rules overlap: the most specific rule wins.
RULE_ORDER = [
    Friction.COGNITIVE_OVERLOAD,
    Friction.FATIGUE,
    Friction.LOW_MOTIVATION,
    Friction.DISTRACTION,
]


def rule_masks(df: pd.DataFrame, t: dict = THRESHOLDS) -> dict[Friction, pd.Series]:
    sleep, stress = df["sleep_hours"], df["stress_level"]
    study, assign = df["study_hours_per_day"], df["assignments_completed"]
    lo, hi = t["sleep_normal"]
    return {
        Friction.FATIGUE: (sleep < t["sleep_low"]) & (stress >= t["stress_high"]),
        Friction.DISTRACTION: (study < t["study_low"]) & (assign <= t["assign_low"]) & (stress <= t["stress_low"]),
        Friction.LOW_MOTIVATION: sleep.between(lo, hi)
        & (stress <= t["stress_low"])
        & (study < t["study_very_low"])
        & (assign <= t["assign_very_low"]),
        Friction.COGNITIVE_OVERLOAD: (stress >= t["stress_very_high"])
        & (study > t["study_high"])
        & (assign <= t["assign_low"]),
    }


def generate_friction_labels(df: pd.DataFrame) -> pd.Series:
    """Return a Series of Friction values (as strings) or None where no rule matches."""
    masks = rule_masks(df)
    conditions = [masks[f].to_numpy() for f in RULE_ORDER]
    choices = [f.value for f in RULE_ORDER]
    labels = np.select(conditions, choices, default="")
    # object dtype so unmatched rows are a real None (not NaN / pandas string-NA).
    return pd.Series(np.where(labels == "", None, labels), index=df.index, dtype=object)
