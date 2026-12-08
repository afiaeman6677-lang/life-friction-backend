"""Export in-app check-ins + the students' own next-day ratings as a retraining dataset.

Each row is one daily log: the 5 check-in inputs, what the models predicted that day, and the
student's own rating of that day (given in the next day's check-in). Rows with a rating are
ground-truth training examples for periodic retraining (next project phase).

Only students who switched on "Use my data to improve the models" (retraining_consent) are
exported. Students are identified by a one-way hash, never by uid, name or email (NFR-PR1).

    # local emulators (uses .env)
    uv run python -m training.export_outcomes
    # production: point at the real project with the service-account key (never commit either)
    FIREBASE_PROJECT_ID=<id> FIREBASE_CREDENTIALS=secrets/firebase-service-account.json \
        uv run python -m training.export_outcomes --labelled-only

The output (data/app_outcomes.csv by default) is real student data and is git-ignored.
"""

import argparse
import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from app.core.firebase import get_db
from app.services.users import uid_hash

COLUMNS = [
    "participant",
    "log_date",
    "day_index",
    "sleep_hours",
    "stress",
    "workload",
    "progress",
    "mood",
    "time_bucket",
    "predicted_friction",
    "predicted_productivity",
    "predicted_focus",
    "model_version",
    "label_productivity",
    "label_focus",
    "label_friction",
    "labelled",
]


def log_row(participant: str, day_index: int, d: dict[str, Any]) -> dict[str, Any]:
    a = d.get("analysis") or {}
    o = d.get("outcome") or {}
    labels = {k: o.get(k) for k in ("productivity", "focus", "friction")}
    return {
        "participant": participant,
        "log_date": d.get("log_date"),
        "day_index": day_index,
        **{k: d.get(k) for k in ("sleep_hours", "stress", "workload", "progress", "mood", "time_bucket")},
        "predicted_friction": a.get("friction_type"),
        "predicted_productivity": (a.get("productivity") or {}).get("level"),
        "predicted_focus": (a.get("focus") or {}).get("level"),
        "model_version": a.get("model_version"),
        **{f"label_{k}": v for k, v in labels.items()},
        "labelled": any(labels.values()),
    }


def collect_rows(db: Any = None, *, labelled_only: bool = False) -> Iterable[dict[str, Any]]:
    db = db or get_db()
    for user in db.collection("users").stream():
        if not (user.to_dict() or {}).get("retraining_consent"):
            continue
        participant = uid_hash(user.id)
        logs = user.reference.collection("logs").order_by("log_date").stream()
        for i, snap in enumerate(logs):
            row = log_row(participant, i, snap.to_dict() or {})
            if row["labelled"] or not labelled_only:
                yield row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data/app_outcomes.csv"))
    p.add_argument("--labelled-only", action="store_true", help="only logs the student rated")
    args = p.parse_args()

    rows = list(collect_rows(labelled_only=args.labelled_only))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    people = {r["participant"] for r in rows}
    labelled = sum(r["labelled"] for r in rows)
    print(f"{len(rows)} logs from {len(people)} consenting students, {labelled} with a self-rating -> {args.out}")


if __name__ == "__main__":
    main()
