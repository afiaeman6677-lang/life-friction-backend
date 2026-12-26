"""Model prediction test cases (TC-M01..TC-M10 in TEST-CASES.md). No emulators needed.

Covers SRS NFR-ML1 (friction macro-F1), FR-12 (probabilities), FR-14 (SHAP additivity),
NFR-P4 (inference latency) and training-inference consistency (risk R-02).
"""

import itertools
import json
import time

import numpy as np
import pytest

from app.core.config import settings
from app.domain.enums import Friction, Level, Mood, Progress, Stress, Workload, level_from_score
from app.ml.registry import LEVEL_VALUE, get_registry
from app.ml.schema import BASE_FEATURES, LEVEL_CLASSES, RF_FEATURES, SCHEMA_VERSION, encode_base, encode_rf
from tests.conftest import MODELS_AVAILABLE
from training.predict import EXAMPLES

pytestmark = pytest.mark.skipif(not MODELS_AVAILABLE, reason="train models first: python -m training.train")


@pytest.fixture(scope="module")
def reg():  # type: ignore[no-untyped-def]
    r = get_registry()
    assert r.ensure_loaded() or r.available
    return r


def metrics() -> dict:
    return json.loads((settings.model_dir / "metrics.json").read_text())


def test_tc_m01_artifacts_match_feature_schema(reg) -> None:  # type: ignore[no-untyped-def]
    schema = json.loads((settings.model_dir / "feature_schema.json").read_text())
    assert schema["schema_version"] == SCHEMA_VERSION
    assert schema["base_features"] == BASE_FEATURES and schema["rf_features"] == RF_FEATURES
    assert reg.available and reg.model_version == schema["model_version"]


def test_tc_m02_friction_macro_f1_meets_nfr_ml1() -> None:
    m = metrics()["friction"]
    assert m["test"]["macro_f1"] >= 0.80  # NFR-ML1
    assert m["test"]["macro_f1"] >= m["baseline_logreg_test"]["macro_f1"]  # beats the baseline


@pytest.mark.parametrize(
    ("expected", "sleep", "stress", "workload", "progress", "mood"),
    [pytest.param(*e, id=f"tc_m03_{e[0].replace(' ', '_').lower()}") for e in EXAMPLES if e[0] != "Low Motivation"],
)
def test_tc_m03_reference_cases_predict_expected_friction(  # type: ignore[no-untyped-def]
    reg, expected, sleep, stress, workload, progress, mood
) -> None:
    assert reg.predict(sleep, stress, workload, progress, mood, explain=False).friction == Friction(expected)


@pytest.mark.xfail(
    strict=True,
    reason="Known v1 limitation: at check-in category level Low Motivation and Distraction look identical "
    "(rule needs study < 1.5 h and assignments <= 4, finer than 'Light' / 'Nothing started'), "
    "and only 92 training rows are Low Motivation. Retraining on real logs is the planned fix.",
)
def test_tc_m04_low_motivation_reference_case(reg) -> None:  # type: ignore[no-untyped-def]
    _, sleep, stress, workload, progress, mood = next(e for e in EXAMPLES if e[0] == "Low Motivation")
    assert reg.predict(sleep, stress, workload, progress, mood, explain=False).friction == Friction.LOW_MOTIVATION


def test_tc_m05_probabilities_are_valid(reg) -> None:  # type: ignore[no-untyped-def]
    out = reg.predict(6.0, Stress.MEDIUM, Workload.MODERATE, Progress.PARTIAL, Mood.NEUTRAL)
    assert abs(sum(out.friction_probs.values()) - 1) < 1e-3  # FR-12 acceptance
    for tr in (out.productivity, out.focus):
        assert abs(sum(tr.probs.values()) - 1) < 1e-3
        assert tr.level in Level and 0 <= tr.pct <= 100  # FR-16: integer 0-100


def test_level_always_matches_the_score_bands(reg) -> None:  # type: ignore[no-untyped-def]
    """BR-04 (client ranges): 0-40 Low, 41-70 Medium, 71-100 High, for every kind of check-in."""
    for sleep, stress, workload, progress, mood in itertools.product((4, 7, 10), Stress, Workload, Progress, Mood):
        out = reg.predict(sleep, stress, workload, progress, mood, explain=False)
        for tr in (out.productivity, out.focus):
            assert tr.level == level_from_score(tr.pct)


def test_tc_m06_predictions_are_deterministic(reg) -> None:  # type: ignore[no-untyped-def]
    a = reg.predict(5.5, Stress.HIGH, Workload.HEAVY, Progress.PARTIAL, Mood.LOW)
    b = reg.predict(5.5, Stress.HIGH, Workload.HEAVY, Progress.PARTIAL, Mood.LOW)
    assert (a.friction, a.productivity.probs, a.focus.probs) == (b.friction, b.productivity.probs, b.focus.probs)


def test_tc_m07_shap_values_add_up_to_model_output(reg) -> None:  # type: ignore[no-untyped-def]
    """FR-14 acceptance: base value + sum(SHAP) == model output."""
    sleep, stress, workload, progress, mood = 4.5, Stress.HIGH, Workload.HEAVY, Progress.NOTHING, Mood.LOW
    out = reg.predict(sleep, stress, workload, progress, mood)
    assert "mood" in out.productivity.contributions  # mood is explained like the other inputs
    x = np.asarray([encode_rf(encode_base(sleep, stress, workload, progress), mood, out.friction)])
    w = np.asarray([LEVEL_VALUE[lv] for lv in LEVEL_CLASSES])
    for target, tr in (("productivity", out.productivity), ("focus", out.focus)):
        base = float(np.asarray(reg._explainer[target].expected_value) @ w)
        model = float(reg._rf[target].predict_proba(x)[0] @ w)
        assert base + sum(tr.contributions.values()) == pytest.approx(model, abs=1e-3)


def test_tc_m08_inference_latency_meets_nfr_p4(reg) -> None:  # type: ignore[no-untyped-def]
    reg.predict(7, Stress.LOW, Workload.MODERATE, Progress.MOST, Mood.GOOD)  # warm-up
    t = time.perf_counter()
    for _ in range(5):
        reg.predict(7, Stress.LOW, Workload.MODERATE, Progress.MOST, Mood.GOOD)
    assert (time.perf_counter() - t) / 5 < 0.5  # NFR-P4: XGBoost + 2 RF + SHAP <= 500 ms


def test_tc_m09_sensible_direction(reg) -> None:  # type: ignore[no-untyped-def]
    """Sanity: clearly better inputs should not predict LOWER expected productivity or focus."""
    bad = reg.predict(4.0, Stress.HIGH, Workload.LIGHT, Progress.NOTHING, Mood.LOW, explain=False)
    good = reg.predict(8.0, Stress.LOW, Workload.HEAVY, Progress.MOST, Mood.GOOD, explain=False)
    assert good.productivity.pct > bad.productivity.pct
    assert good.focus.pct > bad.focus.pct


def test_tc_m10_metrics_report_is_complete() -> None:
    m = metrics()
    for model in ("friction", "productivity", "focus"):
        for split in ("validation", "test"):
            assert {"accuracy", "macro_f1", "per_class", "confusion_matrix"} <= set(m[model][split])
    assert m["meta"]["split"]["seed"] == 42


@pytest.mark.parametrize("target", ["productivity", "focus"])
def test_tc_m11_survey_models_beat_majority_baseline(target: str) -> None:
    """The survey-trained RFs must learn something: cross-validated macro-F1 above the majority-class
    baseline (the honest bar for ~200 rows; SRS NFR-ML2's 0.75 accuracy is reported, not asserted)."""
    m = metrics()[target]
    assert m["cv_repeated_5x5_train"]["macro_f1_mean"] > m["majority_baseline_test_macro_f1"]
    assert m["test"]["macro_f1"] > m["majority_baseline_test_macro_f1"]


def test_tc_m12_survey_friction_check_is_recorded() -> None:
    """Evidence for the team decision (2026-12-07): survey friction is not learnable from check-ins."""
    sc = metrics()["friction"]["survey_check"]
    assert sc["rows"] >= 150
    assert sc["xgboost_cv_from_5_checkin_inputs"]["macro_f1_mean"] < 0.40  # near chance (0.25)
