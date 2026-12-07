"""Run the trained models on one check-in and print the full prediction (demo / manual test).

    uv run python -m training.predict --sleep 4.5 --stress High --workload Light --progress "Partially done" --mood Low
    uv run python -m training.predict --examples          # the 4 reference cases used in TEST-CASES.md

Uses exactly the same code path as the API (app/ml/registry.py), so what you see here is what the
dashboard shows.
"""

import argparse
import sys
import time

from app.domain.enums import Mood, Progress, Stress, Workload
from app.ml.explain import LogContext, top_factors
from app.ml.registry import get_registry

# Reference inputs, one per friction class (chosen to satisfy exactly one weak-label rule).
# Mood does not affect friction (XGBoost input is the 4 base answers); it feeds the two RFs.
EXAMPLES = [
    ("Fatigue", 4.5, Stress.HIGH, Workload.LIGHT, Progress.PARTIAL, Mood.LOW),
    ("Cognitive Overload", 7.0, Stress.HIGH, Workload.HEAVY, Progress.NOTHING, Mood.NEUTRAL),
    ("Distraction", 5.0, Stress.LOW, Workload.LIGHT, Progress.NOTHING, Mood.NEUTRAL),
    ("Low Motivation", 7.5, Stress.LOW, Workload.LIGHT, Progress.NOTHING, Mood.LOW),
]


def bar(p: float, width: int = 20) -> str:
    return "#" * round(p * width) + "." * (width - round(p * width))


def show(sleep: float, stress: Stress, workload: Workload, progress: Progress, mood: Mood) -> None:
    reg = get_registry()
    t0 = time.perf_counter()
    out = reg.predict(sleep, stress, workload, progress, mood)
    ms = (time.perf_counter() - t0) * 1000
    print(
        f"\nInput   sleep={sleep:g}h  stress={stress.value}  workload={workload.value}  "
        f"progress={progress.value}  mood={mood.value}"
    )
    print(f"Model   {out.model_version}   ({ms:.0f} ms incl. SHAP)")
    print(f"\nFriction (XGBoost): {out.friction.value}")
    for name, p in sorted(out.friction_probs.items(), key=lambda kv: -kv[1]):
        print(f"   {name:<20} {bar(p)} {p:6.1%}")
    ctx = LogContext(sleep, stress, workload, progress, out.friction, mood=mood)
    for label, tr in (("Productivity (RF-1)", out.productivity), ("Focus (RF-2)", out.focus)):
        print(f"\n{label}: {tr.level.value}  ({tr.pct}%)")
        for name, p in tr.probs.items():
            print(f"   {name:<20} {bar(p)} {p:6.1%}")
        f = top_factors(tr.contributions, ctx)
        if f["top_driver"]:
            print(f"   Top driver:   {f['top_driver']['text']}")
        if f["top_affector"]:
            print(f"   Top affector: {f['top_affector']['text']}")
        if f["message"]:
            print(f"   {f['message']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sleep", type=float, help="hours, 4-10")
    ap.add_argument("--stress", choices=[s.value for s in Stress])
    ap.add_argument("--workload", choices=[w.value for w in Workload])
    ap.add_argument("--progress", choices=[p.value for p in Progress])
    ap.add_argument("--mood", choices=[m.value for m in Mood], default=Mood.NEUTRAL.value)
    ap.add_argument("--examples", action="store_true", help="run the 4 reference cases")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    if not get_registry().load():
        print(f"Models unavailable ({get_registry().reason}). Train first: uv run python -m training.train")
        return 1
    if args.examples:
        for expected, *inputs in EXAMPLES:
            print("=" * 72 + f"\nReference case, expected friction: {expected}")
            show(*inputs)  # type: ignore[arg-type]
        return 0
    if None in (args.sleep, args.stress, args.workload, args.progress):
        ap.error("give --sleep, --stress, --workload and --progress (or --examples)")
    if not 4 <= args.sleep <= 10:
        ap.error("--sleep must be between 4 and 10")
    show(args.sleep, Stress(args.stress), Workload(args.workload), Progress(args.progress), Mood(args.mood))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
