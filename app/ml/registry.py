"""Model registry: loads the versioned artifacts once and serves predictions + SHAP (SI-2, ADR-04).

Stacked inference (Fig. 4.15):
  base x (1x4) -> XGBoost -> friction probs -> one-hot f -> [x, mood, f] (1x9) -> RF1 / RF2 -> SHAP.

If artifacts are missing or incompatible the registry reports `available = False` with a reason;
the pipeline then saves the log anyway and retries later (FR-12, NFR-R1). Retraining = drop new
files into MODEL_DIR (or point MODEL_DIR elsewhere) and restart; no code change (NFR-M1).
"""

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import shap
from xgboost import XGBClassifier

from app.core.config import settings
from app.domain.enums import Friction, Level, Mood, Progress, Stress, Workload, level_from_score
from app.ml.schema import (
    BASE_FEATURES,
    FRICTION_CLASSES,
    FRICTION_FEATURES,
    LEVEL_CLASSES,
    MOOD_FEATURE,
    RF_FEATURES,
    SCHEMA_VERSION,
    encode_base,
    encode_rf,
)

log = logging.getLogger("app.ml")

# Numeric value of each level, used to turn per-class SHAP values into one signed contribution
# towards "a higher level" (positive = pushes towards High, negative = towards Low).
LEVEL_VALUE = {Level.LOW: 0.0, Level.MEDIUM: 1.0, Level.HIGH: 2.0}


@dataclass
class TargetResult:
    level: Level
    probs: dict[str, float]
    pct: int  # 0-100: expected level scaled (FR-16 "percentages derived from class probabilities")
    contributions: dict[str, float] = field(default_factory=dict)  # feature -> signed SHAP (expected level)
    shap_ok: bool = False


@dataclass
class ModelOutput:
    model_version: str
    friction: Friction
    friction_probs: dict[str, float]
    productivity: TargetResult
    focus: TargetResult


class ModelRegistry:
    RELOAD_COOLDOWN_S = 60.0

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.available = False
        self.reason = "not loaded"
        self.model_version: str | None = None
        self._lock = threading.Lock()
        self._last_attempt = 0.0

    # ---------- loading ----------
    def load(self) -> bool:
        with self._lock:
            self._last_attempt = time.monotonic()
            try:
                self._load_unlocked()
            except FileNotFoundError as e:
                self.available, self.reason = False, f"artifact missing: {Path(e.filename or '').name}"
            except Exception as e:  # incompatible / corrupted artifact
                log.exception("model_load_failed dir=%s", self.model_dir)
                self.available, self.reason = False, f"load failed: {type(e).__name__}"
            if not self.available:
                log.warning("models unavailable: %s (run `python -m training.train`)", self.reason)
            return self.available

    def ensure_loaded(self) -> bool:
        """Lazy retry so models trained after server start get picked up without a restart."""
        if self.available:
            return True
        if time.monotonic() - self._last_attempt < self.RELOAD_COOLDOWN_S:
            return False
        return self.load()

    def _load_unlocked(self) -> None:
        d = self.model_dir
        schema = json.loads((d / "feature_schema.json").read_text())
        if (
            schema.get("schema_version") != SCHEMA_VERSION
            or schema.get("base_features") != BASE_FEATURES
            or schema.get("rf_features") != RF_FEATURES
            or schema.get("friction_classes") != [f.value for f in FRICTION_CLASSES]
            or schema.get("level_classes") != [lv.value for lv in LEVEL_CLASSES]
        ):
            raise ValueError("feature schema mismatch between artifacts and app/ml/schema.py")

        xgb = XGBClassifier()
        xgb.load_model(d / "xgb_friction.json")
        xgb.set_params(n_jobs=1)
        rf_prod = joblib.load(d / "rf_productivity.joblib")
        rf_focus = joblib.load(d / "rf_focus.joblib")
        for rf in (rf_prod, rf_focus):
            if list(rf.classes_) != [0, 1, 2] or rf.n_features_in_ != len(RF_FEATURES):
                raise ValueError("random forest classes/features do not match the schema")

        self._xgb = xgb
        self._rf = {"productivity": rf_prod, "focus": rf_focus}
        self._explainer = {k: shap.TreeExplainer(m) for k, m in self._rf.items()}
        self.model_version = schema.get("model_version", d.name)
        self.available, self.reason = True, "ok"
        log.info("models loaded version=%s", self.model_version)

    # ---------- inference ----------
    def predict(
        self,
        sleep_hours: float,
        stress: Stress,
        workload: Workload,
        progress: Progress,
        mood: Mood,
        *,
        explain: bool = True,
    ) -> ModelOutput:
        if not self.available:
            raise RuntimeError(f"models unavailable: {self.reason}")
        base = encode_base(sleep_hours, stress, workload, progress)

        fp = self._xgb.predict_proba(np.asarray([base]))[0]
        friction = FRICTION_CLASSES[int(np.argmax(fp))]
        friction_probs = {f.value: round(float(p), 4) for f, p in zip(FRICTION_CLASSES, fp, strict=True)}

        x = np.asarray([encode_rf(base, mood, friction)])
        results = {}
        for target, rf in self._rf.items():
            probs = rf.predict_proba(x)[0]
            expected = float(sum(LEVEL_VALUE[lv] * p for lv, p in zip(LEVEL_CLASSES, probs, strict=True)))
            pct = round(expected / 2 * 100)
            tr = TargetResult(
                level=level_from_score(pct),  # BR-04: the level always matches the score shown next to it
                probs={lv.value: round(float(p), 4) for lv, p in zip(LEVEL_CLASSES, probs, strict=True)},
                pct=pct,
            )
            if explain:
                try:
                    tr.contributions = self._explain(target, x)
                    tr.shap_ok = True
                except Exception:
                    log.exception("shap_failed target=%s", target)  # prediction is kept (Algorithm 6 step 15)
            results[target] = tr

        return ModelOutput(
            model_version=self.model_version or "unknown",
            friction=friction,
            friction_probs=friction_probs,
            productivity=results["productivity"],
            focus=results["focus"],
        )

    def _explain(self, target: str, x: np.ndarray) -> dict[str, float]:
        with self._lock:  # TreeExplainer is not guaranteed thread-safe
            sv = self._explainer[target].shap_values(x)
        # shap returns (n, features, classes) for multi-class sklearn models (older: list per class).
        arr = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
        per_class = arr[0]  # (features, classes)
        weights = np.asarray([LEVEL_VALUE[lv] for lv in LEVEL_CLASSES])
        signed = per_class @ weights  # contribution to the expected level
        contrib = dict(zip(RF_FEATURES, signed.tolist(), strict=True))
        # One-hot friction columns are reported as one "friction" feature.
        out = {f: contrib[f] for f in [*BASE_FEATURES, MOOD_FEATURE]}
        out["friction"] = sum(contrib[f] for f in FRICTION_FEATURES)
        return {k: round(v, 5) for k, v in out.items()}


_registry = ModelRegistry(settings.model_dir)


def get_registry() -> ModelRegistry:
    return _registry
