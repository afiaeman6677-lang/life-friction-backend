"""Train the v1 cold-start models on the Kaggle dataset (Fig. 4.14, Table 4.8, Algorithms 3-5).

    uv run python -m training.train                       # default dataset path + artifacts/v1
    uv run python -m training.train --data path.csv --out artifacts/v2 --tune

Steps
 1. Load + validate columns; drop identifiers and prohibited columns.
 2. Weak friction labels from the raw values (training/labeling.py).
 3. Productivity / focus labels from the scores (BR-04: 0-40 / 41-70 / 71-100).
 4. Lock a stratified 70/15/15 split (fixed seed) BEFORE fitting anything.
 5. Fit the discretiser (assignment tertiles) on TRAIN only; encode with app/ml/schema.py.
 6. Baseline Logistic Regression vs XGBoost (friction, rule-labelled rows only).
 7. RF-productivity and RF-focus on [base, one-hot friction]. Friction feature = rule label where a
    rule matched, otherwise XGBoost's prediction (exactly what the app feeds at inference).
 8. Evaluate on validation and the locked test split; save artifacts + metrics + model card.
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from app.core.config import BACKEND_DIR
from app.domain.enums import Friction, level_from_score
from app.ml.schema import (
    BASE_FEATURES,
    FRICTION_CLASSES,
    LEVEL_CLASSES,
    RF_FEATURES,
    SCHEMA_VERSION,
    Discretizer,
    encode_base,
    encode_rf,
)
from training.labeling import RULESET_VERSION, THRESHOLDS, generate_friction_labels

SEED = 42
DEFAULT_DATA = BACKEND_DIR / "data" / "Student-Productivity-data.csv"
REQUIRED = [
    "sleep_hours",
    "stress_level",
    "study_hours_per_day",
    "assignments_completed",
    "productivity_score",
    "focus_score",
]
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=BACKEND_DIR / "artifacts" / "v1")
    ap.add_argument("--tune", action="store_true", help="5-fold CV grid search on the train split")
    args = ap.parse_args()
    t0 = time.perf_counter()

    df = load_dataset(args.data)
    df["friction_rule"] = generate_friction_labels(df)
    df["productivity_label"] = [LEVEL_INDEX[level_from_score(s).value] for s in df.productivity_score]
    df["focus_label"] = [LEVEL_INDEX[level_from_score(s).value] for s in df.focus_score]

    # --- Locked split (stratified on productivity x has-rule-label), before any fitting ---
    strat = df.productivity_label.astype(str) + "_" + df.friction_rule.fillna("none")
    idx_train, idx_tmp = train_test_split(df.index, test_size=0.30, random_state=SEED, stratify=strat)
    idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=strat[idx_tmp])
    train, val, test = df.loc[idx_train], df.loc[idx_val], df.loc[idx_test]

    # --- Preprocessing fitted on TRAIN only ---
    t1, t2 = np.quantile(train.assignments_completed, [1 / 3, 2 / 3])
    disc = Discretizer(progress_cuts=(float(t1), float(t2)))
    X = {name: encode_frame(part, disc) for name, part in (("train", train), ("val", val), ("test", test))}
    parts = {"train": train, "val": val, "test": test}

    # --- XGBoost friction (rule-labelled rows only) ---
    def labelled(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mask = parts[name].friction_rule.notna().to_numpy()
        y = parts[name].friction_rule[mask].map(FRICTION_INDEX).to_numpy()
        return X[name][mask], y, mask

    Xf_tr, yf_tr, _ = labelled("train")
    Xf_val, yf_val, _ = labelled("val")
    Xf_te, yf_te, _ = labelled("test")
    friction_names = [f.value for f in FRICTION_CLASSES]

    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    baseline.fit(Xf_tr, yf_tr)

    xgb_params = {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.1}  # Table 4.10 starting values
    xgb = XGBClassifier(
        **xgb_params,
        objective="multi:softprob",
        num_class=len(FRICTION_CLASSES),
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=1,
        tree_method="hist",
    )
    sw = compute_sample_weight("balanced", yf_tr)
    if args.tune:
        grid = GridSearchCV(
            xgb,
            {"max_depth": [3, 4, 6], "n_estimators": [100, 200, 400], "learning_rate": [0.05, 0.1]},
            scoring="f1_macro",
            cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
            n_jobs=-1,
        )
        grid.fit(Xf_tr, yf_tr, sample_weight=sw)
        xgb, xgb_params = grid.best_estimator_, grid.best_params_
    else:
        xgb.fit(Xf_tr, yf_tr, sample_weight=sw)

    # --- Friction feature for the RFs: rule label if matched, else XGBoost prediction ---
    def friction_feature(name: str) -> list[Friction]:
        pred = xgb.predict(X[name])
        rule = parts[name].friction_rule.to_numpy()
        return [
            Friction(r) if isinstance(r, str) else FRICTION_CLASSES[int(p)] for r, p in zip(rule, pred, strict=True)
        ]

    Xr = {
        name: np.asarray([encode_rf(list(x), f) for x, f in zip(X[name], friction_feature(name), strict=True)])
        for name in X
    }

    rf_params = {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 5}  # Table 4.10 (+ leaf size)
    level_names = [lv.value for lv in LEVEL_CLASSES]
    rfs: dict[str, RandomForestClassifier] = {}
    report: dict = {}
    for target in ("productivity", "focus"):
        y_tr = parts["train"][f"{target}_label"].to_numpy()
        rf = RandomForestClassifier(**rf_params, class_weight="balanced", random_state=SEED, n_jobs=-1)
        if args.tune:
            grid = GridSearchCV(
                rf,
                {"max_depth": [6, 10, 14], "min_samples_leaf": [1, 5, 20]},
                scoring="f1_macro",
                cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                n_jobs=-1,
            )
            grid.fit(Xr["train"], y_tr)
            rf = grid.best_estimator_
        else:
            rf.fit(Xr["train"], y_tr)
        rf.set_params(n_jobs=1)  # single-row inference: avoid thread spin-up cost
        rfs[target] = rf
        report[target] = {
            "params": rf.get_params(),
            "majority_baseline_test_accuracy": majority_baseline(y_tr, parts["test"][f"{target}_label"].to_numpy()),
            "validation": metrics(parts["val"][f"{target}_label"], rf.predict(Xr["val"]), level_names),
            "test": metrics(parts["test"][f"{target}_label"], rf.predict(Xr["test"]), level_names),
        }

    report["friction"] = {
        "params": xgb_params,
        "rule_coverage": {
            "labelled_rows": int(df.friction_rule.notna().sum()),
            "total_rows": len(df),
            "class_counts": df.friction_rule.value_counts().to_dict(),
        },
        "baseline_logreg_test": metrics(yf_te, baseline.predict(Xf_te), friction_names),
        "validation": metrics(yf_val, xgb.predict(Xf_val), friction_names),
        "test": metrics(yf_te, xgb.predict(Xf_te), friction_names),
    }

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
        "rf_features": RF_FEATURES,
        "friction_classes": friction_names,
        "level_classes": level_names,
        "discretizer": disc.to_dict(),
        "friction_ruleset_version": RULESET_VERSION,
        "friction_thresholds": {k: list(v) if isinstance(v, tuple) else v for k, v in THRESHOLDS.items()},
    }
    (out / "feature_schema.json").write_text(json.dumps(schema, indent=2))

    def strip(p: dict) -> dict:
        return {k: v for k, v in p.items() if isinstance(v, int | float | str | bool | type(None))}

    for t in ("productivity", "focus"):
        report[t]["params"] = strip(report[t]["params"])
    report["meta"] = {
        "dataset": args.data.name,
        "rows": len(df),
        "split": {"train": len(train), "val": len(val), "test": len(test), "seed": SEED},
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("scikit-learn", "xgboost", "shap", "numpy", "pandas")},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "model_card.md").write_text(model_card(model_version, report))

    print(f"Saved {model_version} to {out}")
    f, p, fo = report["friction"], report["productivity"], report["focus"]
    print(
        f"  friction  test macro-F1 {f['test']['macro_f1']} (LogReg baseline {f['baseline_logreg_test']['macro_f1']})  "
        f"[NFR-ML1 target >= 0.80]  labelled rows {f['rule_coverage']['labelled_rows']}/{len(df)}"
    )
    for name, r in (("productivity", p), ("focus", fo)):
        recall = min(v["recall"] for v in r["test"]["per_class"].values())
        print(
            f"  {name:<12} test acc {r['test']['accuracy']} (majority {r['majority_baseline_test_accuracy']}) "
            f"macro-F1 {r['test']['macro_f1']} min recall {recall}  [NFR-ML2 acc >= 0.75, recall >= 0.65]"
        )


def model_card(model_version: str, r: dict) -> str:
    f, p, fo = r["friction"], r["productivity"], r["focus"]
    cov = f["rule_coverage"]
    f_test, f_base = f["test"]["macro_f1"], f["baseline_logreg_test"]["macro_f1"]
    p_acc, p_f1, p_base = p["test"]["accuracy"], p["test"]["macro_f1"], p["majority_baseline_test_accuracy"]
    fo_acc, fo_f1, fo_base = fo["test"]["accuracy"], fo["test"]["macro_f1"], fo["majority_baseline_test_accuracy"]
    return f"""# Model card: {model_version}

Trained on the Kaggle Student Productivity and Behavior dataset ({r["meta"]["rows"]} rows).
Split {r["meta"]["split"]}. Packages: {r["meta"]["packages"]}.

## Friction classifier (XGBoost, 4 classes)
- Labels are **weak labels** from rule set `{RULESET_VERSION}` (training/labeling.py), pending
  psychologist validation. Accuracy measures agreement with the rules, not real-world validity.
- Rule coverage: {cov["labelled_rows"]} of {cov["total_rows"]} rows; {cov["class_counts"]}
- Test macro-F1: **{f_test}** (Logistic Regression baseline {f_base}). Target NFR-ML1 >= 0.80.

## Productivity (Random Forest 1)
- Test accuracy **{p_acc}**, macro-F1 {p_f1} (majority-class baseline {p_base}).
- Target NFR-ML2: accuracy >= 0.75 and per-class recall >= 0.65.

## Focus (Random Forest 2)
- Test accuracy **{fo_acc}**, macro-F1 {fo_f1} (majority-class baseline {fo_base}).
- Known limitation: in this dataset `focus_score` is almost uncorrelated (|r| < 0.01) with the four
  allowed inputs (sleep, stress, study hours, assignments), so the v1 focus model cannot be much
  better than the baseline. Retraining on real LifeFriction logs (with mood + derived features) is
  the planned fix (Table 4.10 stage 6).

## Inputs
Base vector: sleep_hours, stress, workload, progress (ordinal). RF input adds one-hot friction.
Mood and derived features are NOT v1 inputs (CON-8). See feature_schema.json and metrics.json.
"""


if __name__ == "__main__":
    main()
