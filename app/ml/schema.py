"""THE feature schema shared by training (training/) and serving (app/ml/registry.py).

SRS risk R-02 / Section 5.1.13: training and inference must use the same feature
names, encodings and order. Never encode features anywhere else.

v2 (survey-trained Random Forests):
  base vector (XGBoost friction input, Table 4.10): sleep_hours (numeric), stress, workload, progress (ordinal 0/1/2)
  RF input: base vector + mood (ordinal 0/1/2) + one-hot friction (4) = 9 features.
Mood is an RF input since v2 because the student survey has it for every row (CON-8: it only became
an input once a dataset with mood existed). The friction model keeps the 4 base inputs.
"""

from dataclasses import dataclass

from app.domain.enums import Friction, Level, Mood, Progress, Stress, Workload

SCHEMA_VERSION = "2.0"

BASE_FEATURES: list[str] = ["sleep_hours", "stress", "workload", "progress"]
MOOD_FEATURE = "mood"
FRICTION_CLASSES: list[Friction] = [
    Friction.FATIGUE,
    Friction.DISTRACTION,
    Friction.LOW_MOTIVATION,
    Friction.COGNITIVE_OVERLOAD,
]
FRICTION_FEATURES: list[str] = [f"friction_{f.name.lower()}" for f in FRICTION_CLASSES]
RF_FEATURES: list[str] = [*BASE_FEATURES, MOOD_FEATURE, *FRICTION_FEATURES]
LEVEL_CLASSES: list[Level] = [Level.LOW, Level.MEDIUM, Level.HIGH]  # label index 0, 1, 2

STRESS_CODE = {Stress.LOW: 0, Stress.MEDIUM: 1, Stress.HIGH: 2}
WORKLOAD_CODE = {Workload.LIGHT: 0, Workload.MODERATE: 1, Workload.HEAVY: 2}
PROGRESS_CODE = {Progress.NOTHING: 0, Progress.PARTIAL: 1, Progress.MOST: 2}
MOOD_CODE = {Mood.LOW: 0, Mood.NEUTRAL: 1, Mood.GOOD: 2}


@dataclass(frozen=True)
class Discretizer:
    """Maps the Kaggle numeric columns into the app's check-in categories (Table 4.8).

    `progress_cuts` are tertile edges of assignments_completed fitted on the TRAIN split only
    and saved into feature_schema.json, so they are reproducible at retraining time.
    """

    stress_cuts: tuple[float, float] = (3, 7)  # 1-3 Low, 4-7 Medium, 8-10 High
    workload_cuts: tuple[float, float] = (2.0, 5.0)  # <2 Light, 2-5 Moderate, >5 Heavy
    progress_cuts: tuple[float, float] = (6.0, 13.0)  # <=t1 Nothing, <=t2 Partial, else Most
    sleep_range: tuple[float, float] = (4.0, 10.0)  # app slider range (FR-07)

    def stress(self, level: float) -> Stress:
        lo, hi = self.stress_cuts
        return Stress.LOW if level <= lo else Stress.MEDIUM if level <= hi else Stress.HIGH

    def workload(self, study_hours: float) -> Workload:
        lo, hi = self.workload_cuts
        return Workload.LIGHT if study_hours < lo else Workload.MODERATE if study_hours <= hi else Workload.HEAVY

    def progress(self, assignments: float) -> Progress:
        lo, hi = self.progress_cuts
        return Progress.NOTHING if assignments <= lo else Progress.PARTIAL if assignments <= hi else Progress.MOST

    def sleep(self, hours: float) -> float:
        lo, hi = self.sleep_range
        return min(hi, max(lo, float(hours)))

    def to_dict(self) -> dict:
        return {
            "stress_cuts": list(self.stress_cuts),
            "workload_cuts": list(self.workload_cuts),
            "progress_cuts": list(self.progress_cuts),
            "sleep_range": list(self.sleep_range),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Discretizer":
        return cls(
            stress_cuts=tuple(d["stress_cuts"]),  # type: ignore[arg-type]
            workload_cuts=tuple(d["workload_cuts"]),  # type: ignore[arg-type]
            progress_cuts=tuple(d["progress_cuts"]),  # type: ignore[arg-type]
            sleep_range=tuple(d["sleep_range"]),  # type: ignore[arg-type]
        )


def encode_base(sleep_hours: float, stress: Stress, workload: Workload, progress: Progress) -> list[float]:
    """Base vector in BASE_FEATURES order."""
    return [
        float(sleep_hours),
        float(STRESS_CODE[Stress(stress)]),
        float(WORKLOAD_CODE[Workload(workload)]),
        float(PROGRESS_CODE[Progress(progress)]),
    ]


def one_hot_friction(friction: Friction) -> list[float]:
    return [1.0 if f == Friction(friction) else 0.0 for f in FRICTION_CLASSES]


def encode_mood(mood: Mood) -> float:
    return float(MOOD_CODE[Mood(mood)])


def encode_rf(base: list[float], mood: Mood, friction: Friction) -> list[float]:
    """RF input in RF_FEATURES order: [x, mood, f] (Table 4.10 stage 3, + mood since v2)."""
    return [*base, encode_mood(mood), *one_hot_friction(friction)]
