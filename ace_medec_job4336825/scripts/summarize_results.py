from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)

    baseline_candidates = [
        run_dir / "baseline_validation_results.json",
        run_dir.parent / "baseline_validation_results.json",
    ]
    train_candidates = [
        run_dir / "train_results.json",
        run_dir.parent / "train_results.json",
    ]

    baseline_path = next((p for p in baseline_candidates if p.is_file()), None)
    train_path = next((p for p in train_candidates if p.is_file()), None)

    if baseline_path:
        baseline = json.loads(baseline_path.read_text())
        print(
            f"Baseline: {baseline['accuracy']:.4f} "
            f"({baseline.get('correct', '?')}/{baseline.get('total', '?')})"
        )
    else:
        print("Baseline file not found.")

    if not train_path:
        raise SystemExit("train_results.json not found")

    train = json.loads(train_path.read_text())
    print("epoch\tstep\taccuracy\tcorrect/total\tbullets\ttokens")
    for record in train.get("results", []):
        val = record["val_result"]
        stats = record["playbook_stats"]
        print(
            f"{record['epoch']}\t{record['step']}\t{val['accuracy']:.4f}\t"
            f"{val['correct']}/{val['total']}\t{stats['total_bullets']}\t"
            f"{record['playbook_num_tokens']}"
        )


if __name__ == "__main__":
    main()
