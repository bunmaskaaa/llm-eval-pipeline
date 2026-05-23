"""
CLI Eval Runner
Usage:
    python run_eval.py --input data/test_cases.json
    python run_eval.py --input data/test_cases.json --output results/run_01.json
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

from eval_engine import run_eval, run_batch, summarize


def main():
    parser = argparse.ArgumentParser(description="Run LLM eval on a test case file.")
    parser.add_argument("--input", required=True, help="Path to JSON test cases file")
    parser.add_argument("--output", default=None, help="Path to save results JSON")
    parser.add_argument("--faith-threshold", type=float, default=0.7)
    parser.add_argument("--rel-threshold", type=float, default=0.7)
    parser.add_argument("--lat-threshold", type=int, default=4000)
    args = parser.parse_args()

    with open(args.input) as f:
        test_cases = json.load(f)

    print(f"\nRunning {len(test_cases)} eval cases...\n")
    results = run_batch(
        test_cases,
        faith_threshold=args.faith_threshold,
        relevance_threshold=args.rel_threshold,
        latency_threshold_ms=args.lat_threshold,
    )

    summary = summarize(results)
    print("\n── Summary ─────────────────────────────")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    output_path = args.output or f"results/run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "results": [vars(r) for r in results]}
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
