from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def require_module(name: str) -> None:
    if importlib.util.find_spec(name) is None:
        raise SystemExit(f"Missing Python module: {name}")


def count_jsonl(path: Path) -> int:
    return sum(1 for line in path.open(encoding="utf-8") if line.strip())


def model_context(config: dict) -> int | None:
    values = [
        config.get("max_position_embeddings"),
        config.get("model_max_length"),
        (config.get("text_config") or {}).get("max_position_embeddings"),
        (config.get("text_config") or {}).get("model_max_length"),
    ]
    numbers = [int(value) for value in values if isinstance(value, (int, float))]
    return max(numbers) if numbers else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--context-length", type=int, default=32768)
    parser.add_argument("--token-budget", type=int, default=10000)
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    model_path = Path(args.model_path).resolve()
    task_config_path = Path(args.task_config).resolve()

    for name in ("openai", "sentence_transformers", "faiss", "numpy", "tiktoken"):
        require_module(name)

    ace_file = root / "src" / "ace" / "ace.py"
    ace_text = ace_file.read_text(encoding="utf-8")
    for marker in ("_enforce_playbook_token_budget", "HARD_PRUNE_APPLIED"):
        if marker not in ace_text:
            raise SystemExit(f"Missing custom hard-pruning marker: {marker}")

    model_config_path = model_path / "config.json"
    if not model_config_path.is_file():
        raise SystemExit(f"Missing model config: {model_config_path}")
    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    declared = model_context(model_config)
    if declared is not None and declared < args.context_length:
        raise SystemExit(
            f"Model context is smaller than requested: {declared} < {args.context_length}"
        )

    if args.token_budget != 10000:
        raise SystemExit(f"This experiment requires token budget 10000, got {args.token_budget}")

    task = json.loads(task_config_path.read_text(encoding="utf-8"))["medec_full_official"]
    expected = {"train_data": 2189, "val_data": 574}
    for key, expected_rows in expected.items():
        path = Path(task[key])
        rows = count_jsonl(path)
        if rows != expected_rows:
            raise SystemExit(f"{key}: expected {expected_rows}, found {rows} in {path}")
        print(f"{key}: {rows} rows ({path})")

    print("Preflight passed.")


if __name__ == "__main__":
    main()
