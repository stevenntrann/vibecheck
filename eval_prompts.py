"""
Evaluate how well the LLM turns playlist requests into filters.

Runs every request in eval_cases.json through parse_prompt + validate_filters
(no Spotify calls) and checks the filters against what each case expects.

Usage:
    python eval_prompts.py
    python eval_prompts.py --models gemma4:e4b llama3.2
    python eval_prompts.py --verbose

Each case can check:
    genres_any     at least one picked genre contains one of these strings
    years          picked year range sits inside this era (2-year slack)
    recent         no era given, so years should be recent (last ~20 years)
    size           exact playlist size the user asked for
    name_contains  playlist name the user asked for
Every case also checks "specific": the genres can't all be broad ones like
"indie" or "pop" (the system prompt tells the model to avoid that).
"""

import argparse
import json
import os
import time

from playlist_generator import CURRENT_YEAR, LLM_MODEL, parse_prompt, validate_filters

BROAD_GENRES = {"indie", "pop", "rock", "hip hop", "rap", "electronic", "music"}
YEAR_SLACK = 2


def check_case(case, f):
    """Return {check_name: passed} for one case."""
    results = {}
    genres = f.get("genres", [])

    if case.get("genres_any"):
        results["genres"] = any(w in g for w in case["genres_any"] for g in genres)

    results["specific"] = bool(genres) and not all(g in BROAD_GENRES for g in genres)

    if "years" in case:
        lo, hi = case["years"]
        yrs = f.get("years")
        results["years"] = bool(yrs) and yrs[0] >= lo - YEAR_SLACK and yrs[1] <= hi + YEAR_SLACK
    elif case.get("recent"):
        yrs = f.get("years")
        results["years"] = bool(yrs) and yrs[0] >= CURRENT_YEAR - 20

    if "size" in case:
        results["size"] = f.get("size") == case["size"]

    if "name_contains" in case:
        results["name"] = case["name_contains"] in f.get("name", "").lower()

    return results


def run_model(model, cases, verbose):
    print(f"\n=== {model} ===")
    rows, latencies = [], []
    for case in cases:
        start = time.time()
        try:
            f = validate_filters(parse_prompt(case["prompt"], model))
            error = None
        except Exception as e:
            f, error = {}, str(e)
        latencies.append(time.time() - start)

        checks = check_case(case, f) if not error else {"error": False}
        passed = all(checks.values())
        rows.append({"prompt": case["prompt"], "filters": f, "checks": checks,
                     "passed": passed, "error": error})

        mark = "PASS" if passed else "FAIL"
        failed = [k for k, v in checks.items() if not v]
        line = f"  {mark}  {case['prompt']}"
        if failed:
            line += f"   (failed: {', '.join(failed)})"
        print(line)
        if verbose or not passed:
            print(f"        {error or f}")

    # summary
    n = len(rows)
    n_pass = sum(r["passed"] for r in rows)
    per_check = {}
    for r in rows:
        for k, v in r["checks"].items():
            per_check.setdefault(k, []).append(v)

    print(f"\n  overall: {n_pass}/{n} cases passed ({100 * n_pass / n:.0f}%)")
    for k, vals in per_check.items():
        print(f"  {k:<9} {sum(vals)}/{len(vals)} ({100 * sum(vals) / len(vals):.0f}%)")
    print(f"  avg time per request: {sum(latencies) / n:.1f}s")

    return {"model": model, "passed": n_pass, "total": n,
            "accuracy": n_pass / n,
            "per_check": {k: sum(v) / len(v) for k, v in per_check.items()},
            "avg_seconds": sum(latencies) / n,
            "cases": rows}


def main():
    p = argparse.ArgumentParser(description="Evaluate prompt -> filter accuracy.")
    p.add_argument("--models", nargs="+", default=[LLM_MODEL])
    p.add_argument("--cases", default="eval_cases.json")
    p.add_argument("--verbose", action="store_true", help="print filters for passing cases too")
    args = p.parse_args()

    with open(args.cases) as fh:
        cases = json.load(fh)

    summaries = [run_model(m, cases, args.verbose) for m in args.models]

    if len(summaries) > 1:
        print("\n=== comparison ===")
        for s in summaries:
            print(f"  {s['model']:<20} {100 * s['accuracy']:.0f}%   {s['avg_seconds']:.1f}s/request")

    os.makedirs("eval_results", exist_ok=True)
    for s in summaries:
        path = os.path.join("eval_results", f"{s['model'].replace(':', '_')}.json")
        with open(path, "w") as fh:
            json.dump(s, fh, indent=2)
    print("\nSaved detailed results to eval_results/")


if __name__ == "__main__":
    main()