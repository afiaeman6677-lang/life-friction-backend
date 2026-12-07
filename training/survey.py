"""Convert the LifeFriction student survey (Google Forms export) into the anonymised training CSV.

    uv run --with openpyxl python -m training.survey "path/to/Responses.xlsx"   # .xlsx export
    uv run python -m training.survey "path/to/Responses.csv"                      # or the .csv export

Writes data/survey_responses.csv with ONLY the coded check-in answers and the three labels. The
export's timestamp and every free-text field are dropped, so the committed file holds no personal
data. Re-run it whenever more responses come in, then retrain (python -m training.train).

Question -> column (matched by the question number, so the long wording can change):
  Q4 sleep            -> sleep_hours  (bucket -> app value in 0.5 h steps, 4-10 like the check-in slider)
  Q6 stress           -> stress       (Not much / Some / A lot of stress -> Low / Medium / High)
  Q7 mood             -> mood         (Good / Okay / Not so good -> Good / Neutral / Low)
  Q8 workload         -> workload     (Light / Moderate / Heavy)
  Q9 work done        -> progress     (None / Some / Most of it -> Nothing started / Partially done / Most tasks done)
  Q16 productivity    -> productivity (Low / Medium / High)   label of RF-1
  Q17 focus           -> focus        (Low / Medium / High)   label of RF-2
  Q15 first thing     -> friction_self (self-reported friction; used only for the learnability check,
                         see training/train.py: it is NOT predictable from the check-in answers)
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from app.core.config import BACKEND_DIR
from app.domain.enums import Friction, Level, Mood, Progress, Stress, Workload

DEFAULT_OUT = BACKEND_DIR / "data" / "survey_responses.csv"
COLUMNS = ["sleep_hours", "stress", "workload", "progress", "mood", "productivity", "focus", "friction_self"]

SLEEP = {  # survey bucket -> a value the app's slider can produce (4-10 h, 0.5 steps)
    "less than 4": 4.0,
    "4-5": 4.5,
    "5-6": 5.5,
    "6-7": 6.5,
    "7-8": 7.5,
    "8-9": 8.5,
    "more than 9": 9.5,
}
STRESS = {"not much stress": Stress.LOW, "some stress": Stress.MEDIUM, "a lot of stress": Stress.HIGH}
MOOD = {"good": Mood.GOOD, "okay": Mood.NEUTRAL, "not so good": Mood.LOW}
WORKLOAD = {"light": Workload.LIGHT, "moderate": Workload.MODERATE, "heavy": Workload.HEAVY}
PROGRESS = {
    "none of it": Progress.NOTHING,
    "some of it": Progress.PARTIAL,
    "most of it": Progress.MOST,
    "all of it": Progress.MOST,
}
LEVEL = {"low": Level.LOW, "medium": Level.MEDIUM, "high": Level.HIGH}
FRICTION_SELF = {
    "i get tired or mentally drained": Friction.FATIGUE,
    "i get distracted": Friction.DISTRACTION,
    "i lose motivation": Friction.LOW_MOTIVATION,
    "i keep putting it off": Friction.LOW_MOTIVATION,
    "i feel overwhelmed by how much or how hard the work is": Friction.COGNITIVE_OVERLOAD,
}


# Google Forms uses an en dash ("4-5 hours" with U+2013); exports can also carry other dashes or U+FFFD.
_DASHES = re.compile(r"\s*[" + re.escape("".join(chr(c) for c in range(0x2010, 0x2016)) + chr(0xFFFD) + "-") + r"]\s*")


def _norm(v: object) -> str:
    """Lower-case, collapse spaces, and turn any dash variant (or a mangled one) into '-'."""
    s = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
    s = _DASHES.sub("-", s.strip().lower())
    return re.sub(r"\s+", " ", s).replace(" hours", "")


def _column(df: pd.DataFrame, number: int) -> pd.Series:
    """The column whose header starts with '<number>.' (e.g. '16.Overall, how productive...')."""
    hits = [c for c in df.columns if re.match(rf"^\s*{number}\s*\.", str(c))]
    if len(hits) != 1:
        raise SystemExit(f"Expected exactly one column for question {number}, found {len(hits)}: {hits}")
    return df[hits[0]]


def _map(series: pd.Series, table: dict) -> pd.Series:
    return series.map(lambda v: table.get(_norm(v)))


def convert(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    answers = raw.drop(columns=[c for c in raw.columns if str(c).strip().lower() == "timestamp"])
    dedup = answers.loc[~answers.duplicated()]  # the same answers submitted twice
    out = pd.DataFrame(
        {
            "sleep_hours": _map(_column(dedup, 4), SLEEP),
            "stress": _map(_column(dedup, 6), STRESS),
            "workload": _map(_column(dedup, 8), WORKLOAD),
            "progress": _map(_column(dedup, 9), PROGRESS),
            "mood": _map(_column(dedup, 7), MOOD),
            "productivity": _map(_column(dedup, 16), LEVEL),
            "focus": _map(_column(dedup, 17), LEVEL),
            "friction_self": _map(_column(dedup, 15), FRICTION_SELF),
        }
    )
    inputs_ok = out[["sleep_hours", "stress", "workload", "progress", "mood"]].notna().all(axis=1)
    clean = out.loc[inputs_ok].reset_index(drop=True)
    for c in COLUMNS[1:]:  # enums -> their exact app labels
        clean[c] = clean[c].map(lambda v: v.value if v is not None and not pd.isna(v) else None)
    stats = {
        "responses": len(raw),
        "duplicates_dropped": len(answers) - len(dedup),
        "incomplete_inputs_dropped": int((~inputs_ok).sum()),
        "rows": len(clean),
        "with_productivity": int(clean.productivity.notna().sum()),
        "with_focus": int(clean.focus.notna().sum()),
        "with_friction_self": int(clean.friction_self.notna().sum()),
    }
    return clean[COLUMNS], stats


def read_export(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        try:
            return pd.read_excel(path)
        except ImportError:
            raise SystemExit(
                "Reading .xlsx needs openpyxl: uv run --with openpyxl python -m training.survey ..."
            ) from None
    return pd.read_csv(path, encoding="utf-8-sig")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path, help="Google Forms responses (.xlsx or .csv)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    df, stats = convert(read_export(args.export))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    print(f"Wrote {args.out} ({stats['rows']} rows)")
    for k, v in stats.items():
        print(f"  {k:<26} {v}")
    for c in ("productivity", "focus", "friction_self"):
        print(f"  {c:<26} {df[c].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
