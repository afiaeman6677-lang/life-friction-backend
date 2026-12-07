"""Train the v2 models (Fig. 4.14, Table 4.8, Algorithms 3-5).

    uv run python -m training.train                    # default data paths -> artifacts/v2
    uv run python -m training.train --tune             # + 5-fold CV grid search on the train splits

Data
  * Friction (XGBoost): Kaggle Student Productivity dataset + expert weak-label rules
    (training/labeling.py). The student survey cannot supervise friction: its self-reported friction
    (Q15) is not predictable from the check-in answers (cross-validated macro-F1 at chance level,
    recorded in metrics.json -> friction.survey_check), so the team chose expert rules.
  * Productivity / focus (2x Random Forest): the LifeFriction student survey (data/survey_responses.csv,
    made by training/survey.py) with the students' OWN ratings as labels, and mood as an input.

Steps
 1. Kaggle: load, rule labels, lock a stratified 70/15/15 split BEFORE fitting, fit the discretiser on
    TRAIN only, train baseline Logistic Regression vs XGBoost on the rule-labelled rows.
 2. Survey: encode [sleep, stress, workload, progress] exactly like the app, add XGBoost's friction
    prediction (what the app feeds at inference) and mood -> RF input (app/ml/schema.py).
 3. Per target: lock a stratified 80/20 split, evaluate with 5-fold out-of-fold predictions on the
    train part ("validation"), repeated 5x5 CV for a stable score, and once on the locked test part.
 4. Save artifacts + feature_schema.json + metrics.json + model_card.md.
"""

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from app.core.config import BACKEND_DIR
from app.domain.enums import Mood, Progress, Stress, Workload, level_from_score
from app.ml.schema import (
    BASE_FEATURES,
    FRICTION_CLASSES,
    LEVEL_CLASSES,
    MOOD_FEATURE,
    RF_FEATURES,
    SCHEMA_VERSION,
    Discretizer,
    encode_base,
    encode_rf,
)
from training.labeling import RULESET_VERSION, THRESHOLDS, generate_friction_labels

SEED = 42
DEFAULT_DATA = BACKEND_DIR / "data" / "Student-Productivity-data.csv"
DEFAULT_SURVEY = BACKEND_DIR / "data" / "survey_responses.csv"
# Small survey (~200 rows): shallow trees. Chosen by 5-fold CV grid search on the train split
# (python -m training.train --tune, 2026-12-07), never on the test split.
RF_PARAMS = {
    "productivity": {"n_estimators": 300, "max_depth": 5, "min_samples_leaf": 1},
    "focus": {"n_estimators": 300, "max_depth": 5, "min_samples_leaf": 10},
}
RF_GRID = {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 5, 10]}
REQUIRED = [
    "sleep_hours",
    "stress_level",
    "study_hours_per_day",
    "assignments_completed",
    "productivity_score",
    "focus_score",
]
SURVEY_REQUIRED = ["sleep_hours", "stress", "workload", "progress", "mood", "productivity", "focus", "friction_self"]
FRICTION_INDEX = {f.value: i for i, f in enumerate(FRICTION_CLASSES)}
LEVEL_INDEX = {lv.value: i for i, lv in enumerate(LEVEL_CLASSES)}


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Dataset is missing required columns: {missing}")
    df = df[REQUIRED].dropna().reset_index(drop=True)  # identifiers & prohibited columns dropped here
    for c in REQUIRED:
        df[c] = pd.to_numeric(df[c], errors="raise")
    return df


def load_survey(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in SURVEY_REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Survey file is missing columns {missing}; regenerate it with python -m training.survey")
    df = df.dropna(subset=["sleep_hours", "stress", "workload", "progress", "mood"]).reset_index(drop=True)
    # Validate every value against the app's enums (raises on anything unexpected).
    for col, enum in (("stress", Stress), ("workload", Workload), ("progress", Progress), ("mood", Mood)):
        df[col] = df[col].map(enum)
    return df


def encode_frame(df: pd.DataFrame, disc: Discretizer) -> np.ndarray:
    rows = [
        encode_base(
            disc.sleep(r.sleep_hours),
            disc.stress(r.stress_level),
            disc.workload(r.study_hours_per_day),
            disc.progress(r.assignments_completed),
        )
        for r in df.itertuples(index=False)
    ]
    return np.asarray(rows, dtype=float)


def encode_survey_base(df: pd.DataFrame) -> np.ndarray:
    return np.asarray(
        [encode_base(r.sleep_hours, r.stress, r.workload, r.progress) for r in df.itertuples(index=False)],
        dtype=float,
    )


def metrics(y_true, y_pred, labels: list[str]) -> dict:  # type: ignore[no-untyped-def]
    idx = list(range(len(labels)))
    rep = classification_report(y_true, y_pred, labels=idx, target_names=labels, output_dict=True, zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=idx, average="macro", zero_division=0)), 4),
        "per_class": {
            k: {m: round(float(v[m]), 4) for m in ("precision", "recall", "f1-score", "support")}
            for k, v in rep.items()
            if k in labels
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
    }


def majority_baseline(y_train: np.ndarray, y_eval: np.ndarray) -> float:
    major = np.bincount(y_train).argmax()
    return round(float((y_eval == major).mean()), 4)


def majority_macro_f1(y_train: np.ndarray, y_eval: np.ndarray, n_classes: int) -> float:
    pred = np.full_like(y_eval, np.bincount(y_train).argmax())
    return round(float(f1_score(y_eval, pred, labels=list(range(n_classes)), average="macro")), 4)


def repeated_cv(model, X: np.ndarray, y: np.ndarray) -> dict:  # type: ignore[no-untyped-def]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    s = cross_val_score(model, X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
    return {"macro_f1_mean": round(float(s.mean()), 4), "macro_f1_std": round(float(s.std()), 4), "folds": len(s)}


# ---------------------------------------------------------------- friction (Kaggle + rules)
def train_friction(df: pd.DataFrame, tune: bool) -> tuple[XGBClassifier, dict, Discretizer, dict]:
    df["friction_rule"] = generate_friction_labels(df)
    # Same locked split as v1 (stratified on productivity band x rule label), so the friction model is
    # unchanged from the version already validated in TEST-CASES.md.
    prod_band = [LEVEL_INDEX[level_from_score(s).value] for s in df.productivity_score]
    strat = pd.Series(prod_band, index=df.index).astype(str) + "_" + df.friction_rule.fillna("none")
    idx_train, idx_tmp = train_test_split(df.index, test_size=0.30, random_state=SEED, stratify=strat)
    idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=strat[idx_tmp])
    parts = {"train": df.loc[idx_train], "val": df.loc[idx_val], "test": df.loc[idx_test]}

    t1, t2 = np.quantile(parts["train"].assignments_completed, [1 / 3, 2 / 3])  # fitted on TRAIN only
    disc = Discretizer(progress_cuts=(float(t1), float(t2)))

    def labelled(name: str) -> tuple[np.ndarray, np.ndarray]:
        p = parts[name]
        mask = p.friction_rule.notna().to_numpy()
        return encode_frame(p, disc)[mask], p.friction_rule[mask].map(FRICTION_INDEX).to_numpy()

    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = labelled("train"), labelled("val"), labelled("test")
    names = [f.value for f in FRICTION_CLASSES]

    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    baseline.fit(X_tr, y_tr)

    params = {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.1}  # Table 4.10 starting values
    xgb = XGBClassifier(
        **params,
        objective="multi:softprob",
        num_class=len(FRICTION_CLASSES),
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=1,
        tree_method="hist",
    )
    sw = compute_sample_weight("balanced", y_tr)
    if tune:
        grid = GridSearchCV(
            xgb,
            {"max_depth": [3, 4, 6], "n_estimators": [100, 200, 400], "learning_rate": [0.05, 0.1]},
            scoring="f1_macro",
            cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
            n_jobs=-1,
        )
        grid.fit(X_tr, y_tr, sample_weight=sw)
        xgb, params = grid.best_estimator_, grid.best_params_
    else:
        xgb.fit(X_tr, y_tr, sample_weight=sw)

    report = {
        "data": "Kaggle Student Productivity dataset, weak labels from expert rules",
        "params": params,
        "rule_coverage": {
            "labelled_rows": int(df.friction_rule.notna().sum()),
            "total_rows": len(df),
            "class_counts": df.friction_rule.value_counts().to_dict(),
        },
        "split": {k: len(v) for k, v in parts.items()},
        "baseline_logreg_test": metrics(y_te, baseline.predict(X_te), names),
        "validation": metrics(y_val, xgb.predict(X_val), names),
        "test": metrics(y_te, xgb.predict(X_te), names),
    }
    return xgb, report, disc, parts


def survey_friction_check(survey: pd.DataFrame, X_base: np.ndarray, xgb: XGBClassifier) -> dict:
    """Can the survey's self-reported friction be learnt from the check-in answers? (Decision evidence.)"""
    m = survey.friction_self.notna().to_numpy()
    if m.sum() < 25:
        return {"skipped": "too few rows with a self-reported friction"}
    X = np.column_stack([X_base, survey.mood.map(lambda v: {"Low": 0, "Neutral": 1, "Good": 2}[v.value])])[m]
    y = survey.friction_self[m].map(FRICTION_INDEX).to_numpy()
    probe = XGBClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, eval_metric="mlogloss", random_state=SEED)
    rule_pred = xgb.predict(X_base[m])
    return {
        "question": "Q15: 'When your studying starts going badly, what usually happens FIRST?'",
        "rows": int(m.sum()),
        "class_counts": survey.friction_self[m].value_counts().to_dict(),
        "chance_macro_f1": 0.25,
        "xgboost_cv_from_5_checkin_inputs": repeated_cv(probe, X, y),
        "logreg_cv_from_5_checkin_inputs": repeated_cv(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")), X, y
        ),
        "agreement_rule_model_vs_self_report": round(float((rule_pred == y).mean()), 4),
        "conclusion": "Self-reported friction is not predictable from the check-in answers, so friction is "
        "trained on expert-rule labels (team decision, 2026-12-07).",
    }


# ---------------------------------------------------------------- productivity / focus (survey)
def train_rf(X: np.ndarray, y: np.ndarray, params: dict, tune: bool) -> tuple[RandomForestClassifier, dict]:
    names = [lv.value for lv in LEVEL_CLASSES]
    idx = np.arange(len(y))
    i_tr, i_te = train_test_split(idx, test_size=0.20, random_state=SEED, stratify=y)  # locked before fitting
    X_tr, y_tr, X_te, y_te = X[i_tr], y[i_tr], X[i_te], y[i_te]

    rf = RandomForestClassifier(**params, class_weight="balanced", random_state=SEED, n_jobs=-1)
    if tune:
        grid = GridSearchCV(
            rf, RF_GRID, scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1
        )
        grid.fit(X_tr, y_tr)
        rf = grid.best_estimator_
    oof = cross_val_predict(rf, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    cv = repeated_cv(rf, X_tr, y_tr)
    rf.fit(X_tr, y_tr)
    rf.set_params(n_jobs=1)  # single-row inference: avoid thread spin-up cost

    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    logreg_cv = repeated_cv(logreg, X_tr, y_tr)  # same folds as the RF: the fair comparison on ~150 rows
    logreg.fit(X_tr, y_tr)
    report = {
        "params": {k: v for k, v in rf.get_params().items() if isinstance(v, int | float | str | bool | type(None))},
        "split": {"train": len(y_tr), "test": len(y_te), "seed": SEED},
        "class_counts": {names[k]: int(v) for k, v in zip(*np.unique(y, return_counts=True), strict=True)},
        "majority_baseline_test_accuracy": majority_baseline(y_tr, y_te),
        "majority_baseline_test_macro_f1": majority_macro_f1(y_tr, y_te, len(names)),
        "baseline_logreg_test": metrics(y_te, logreg.predict(X_te), names),
        "baseline_logreg_cv_repeated_5x5_train": logreg_cv,
        "validation": {**metrics(y_tr, oof, names), "method": "5-fold out-of-fold predictions on the train split"},
        "cv_repeated_5x5_train": cv,
        "test": metrics(y_te, rf.predict(X_te), names),
        "feature_importance": {
            f: round(float(v), 4)
            for f, v in sorted(zip(RF_FEATURES, rf.feature_importances_, strict=True), key=lambda kv: -kv[1])
        },
    }
    return rf, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Kaggle CSV (friction model)")
    ap.add_argument("--survey", type=Path, default=DEFAULT_SURVEY, help="survey CSV (productivity / focus)")
    ap.add_argument("--out", type=Path, default=BACKEND_DIR / "artifacts" / "v2")
    ap.add_argument("--tune", action="store_true", help="5-fold CV grid search on the train splits")
    args = ap.parse_args()
    t0 = time.perf_counter()

    kaggle = load_dataset(args.data)
    xgb, friction_report, disc, _ = train_friction(kaggle, args.tune)

    survey = load_survey(args.survey)
    X_base = encode_survey_base(survey)
    survey_friction = [FRICTION_CLASSES[int(p)] for p in xgb.predict(X_base)]  # exactly what the app feeds
    X_rf = np.asarray(
        [encode_rf(list(x), m, f) for x, m, f in zip(X_base, survey.mood, survey_friction, strict=True)],
        dtype=float,
    )
    friction_report["survey_check"] = survey_friction_check(survey, X_base, xgb)

    rfs: dict[str, RandomForestClassifier] = {}
    report: dict = {"friction": friction_report}
    for target in ("productivity", "focus"):
        has = survey[target].notna().to_numpy()
        y = survey[target][has].map(LEVEL_INDEX).to_numpy()
        rfs[target], report[target] = train_rf(X_rf[has], y, RF_PARAMS[target], args.tune)
        report[target]["data"] = "LifeFriction student survey, labels = students' own ratings (Q16 / Q17)"

    # --- Save artifacts (SRS Table 4.8 names) ---
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    xgb.save_model(out / "xgb_friction.json")
    joblib.dump(rfs["productivity"], out / "rf_productivity.joblib", compress=3)
    joblib.dump(rfs["focus"], out / "rf_focus.joblib", compress=3)

    model_version = f"{out.name}-{datetime.now(UTC):%Y%m%d%H%M}"
    schema = {
        "schema_version": SCHEMA_VERSION,
        "model_version": model_version,
        "base_features": BASE_FEATURES,
        "mood_feature": MOOD_FEATURE,
        "rf_features": RF_FEATURES,
        "friction_classes": [f.value for f in FRICTION_CLASSES],
        "level_classes": [lv.value for lv in LEVEL_CLASSES],
        "discretizer": disc.to_dict(),
        "friction_ruleset_version": RULESET_VERSION,
        "friction_thresholds": {k: list(v) if isinstance(v, tuple) else v for k, v in THRESHOLDS.items()},
    }
    (out / "feature_schema.json").write_text(json.dumps(schema, indent=2))

    report["meta"] = {
        "datasets": {
            "friction": {"file": args.data.name, "rows": len(kaggle)},
            "productivity_focus": {"file": args.survey.name, "rows": len(survey)},
        },
        "split": {"seed": SEED, "friction": friction_report["split"], "survey_test_size": 0.2},
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("scikit-learn", "xgboost", "shap", "numpy", "pandas")},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "model_card.md").write_text(model_card(model_version, report), encoding="utf-8")

    print(f"Saved {model_version} to {out}")
    f, sc = report["friction"], report["friction"]["survey_check"]
    print(
        f"  friction  test macro-F1 {f['test']['macro_f1']} (LogReg baseline {f['baseline_logreg_test']['macro_f1']})"
        f"  [NFR-ML1 target >= 0.80]  rule-labelled rows {f['rule_coverage']['labelled_rows']}/{len(kaggle)}"
    )
    if "xgboost_cv_from_5_checkin_inputs" in sc:
        print(
            f"  survey check: self-reported friction from check-in answers, CV macro-F1 "
            f"{sc['xgboost_cv_from_5_checkin_inputs']['macro_f1_mean']} (chance 0.25)"
        )
    for name in ("productivity", "focus"):
        r = report[name]
        recall = min(v["recall"] for v in r["test"]["per_class"].values())
        print(
            f"  {name:<12} CV macro-F1 {r['cv_repeated_5x5_train']['macro_f1_mean']}"
            f"+-{r['cv_repeated_5x5_train']['macro_f1_std']}  test acc {r['test']['accuracy']} "
            f"macro-F1 {r['test']['macro_f1']} (majority F1 {r['majority_baseline_test_macro_f1']}, "
            f"LogReg F1 {r['baseline_logreg_test']['macro_f1']}) min recall {recall}"
        )


def model_card(model_version: str, r: dict) -> str:
    f, p, fo, meta = r["friction"], r["productivity"], r["focus"], r["meta"]
    cov, sc = f["rule_coverage"], f["survey_check"]
    sc_line = (
        f"XGBoost {sc['xgboost_cv_from_5_checkin_inputs']['macro_f1_mean']} / Logistic Regression "
        f"{sc['logreg_cv_from_5_checkin_inputs']['macro_f1_mean']} macro-F1 (repeated 5x5 CV, chance = 0.25)"
        if "xgboost_cv_from_5_checkin_inputs" in sc
        else sc.get("skipped", "")
    )

    def rf_block(title: str, x: dict) -> str:
        cv, test = x["cv_repeated_5x5_train"], x["test"]
        recall = {k: v["recall"] for k, v in test["per_class"].items()}
        maj_f1, maj_acc = x["majority_baseline_test_macro_f1"], x["majority_baseline_test_accuracy"]
        return f"""## {title}
- Data: {x["data"]}. Classes {x["class_counts"]}; split {x["split"]}.
- Cross-validated macro-F1 (train split, 5x5): **{cv["macro_f1_mean"]} ± {cv["macro_f1_std"]}**
  (Logistic Regression on the same folds: {x["baseline_logreg_cv_repeated_5x5_train"]["macro_f1_mean"]}).
- Locked test: accuracy {test["accuracy"]}, macro-F1 **{test["macro_f1"]}**, recall per class {recall}.
- Baselines on the same test split: majority class macro-F1 {maj_f1} (accuracy {maj_acc}),
  Logistic Regression macro-F1 {x["baseline_logreg_test"]["macro_f1"]}.
- Most important inputs: {", ".join(list(x["feature_importance"])[:4])}.
"""

    return f"""# Model card: {model_version}

Datasets: friction = {meta["datasets"]["friction"]}; productivity / focus = {meta["datasets"]["productivity_focus"]}.
Packages: {meta["packages"]}.

## Friction classifier (XGBoost, 4 classes)
- Labels are **weak labels** from expert rule set `{RULESET_VERSION}` (training/labeling.py) applied to
  the Kaggle dataset, pending psychologist validation. Accuracy measures agreement with the rules.
- Rule coverage: {cov["labelled_rows"]} of {cov["total_rows"]} rows; {cov["class_counts"]}
- Test macro-F1: **{f["test"]["macro_f1"]}** (Logistic Regression baseline
  {f["baseline_logreg_test"]["macro_f1"]}). Target NFR-ML1 >= 0.80.
- Why not the survey: the {sc.get("rows", "?")} students' self-reported friction (Q15) could not be predicted
  from the check-in answers: {sc_line}. Students in every friction group reported similar sleep,
  stress, workload, progress and mood. Planned fix: collect an optional daily "what got in your way?"
  answer in the app and retrain on those real labels.

{rf_block("Productivity (Random Forest 1)", p)}
{rf_block("Focus (Random Forest 2)", fo)}
## Inputs
Friction model: sleep_hours, stress, workload, progress. Random Forests: the same + mood + one-hot
friction (XGBoost's prediction, exactly as at inference). See feature_schema.json and metrics.json.

## Limitations
- ~200 survey responses from one university, answered as "a normal day" while the app predicts each day;
  scores will improve once real daily check-ins (with consent) are used for retraining.
- High productivity / focus are rare in the survey (about 8-11%), so their recall is the least reliable.
- SRS targets NFR-ML2 (accuracy >= 0.75, recall >= 0.65) are not met at this data size; report as is.
"""


if __name__ == "__main__":
    main()
