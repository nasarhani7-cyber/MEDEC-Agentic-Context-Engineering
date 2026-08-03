"""Run the full-data MEDEC offline adaptation used for job 4336825."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from openai import OpenAI

from .data_processor import DataProcessor, load_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-name", default="medec_full_official")
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--save-path", required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--max-num-rounds", type=int, default=5)
    parser.add_argument("--curator-frequency", type=int, default=1)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--playbook-token-budget", type=int, default=100000)
    parser.add_argument("--test-workers", type=int, default=20)
    parser.add_argument("--bulletpoint-analyzer-threshold", type=float, default=0.90)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--initial-playbook-path", default=None)
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--disable-bulletpoint-analyzer", action="store_true")
    return parser.parse_args()



def load_task_config(path: Path, task_name: str) -> Dict[str, str]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if task_name not in config:
        raise KeyError(f"Task {task_name!r} not found in {path}")
    task = config[task_name]
    for key in ("train_data", "val_data"):
        if key not in task:
            raise KeyError(f"Missing {key!r} for task {task_name!r}")
    return task


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    config_path = Path(args.config_path).resolve()
    save_path = Path(args.save_path).resolve()
    save_path.mkdir(parents=True, exist_ok=True)

    # Redirect all three role clients to the local SGLang endpoint.
    import ace.ace as official_ace_module

    def initialize_local_clients(_: str):
        client = OpenAI(
            api_key=args.api_key,
            base_url=args.api_base,
            timeout=args.request_timeout,
            max_retries=0,
        )
        return client, client, client

    official_ace_module.initialize_clients = initialize_local_clients
    from ace import ACE

    task_config = load_task_config(config_path, args.task_name)
    processor = DataProcessor(task_name=args.task_name)
    train_samples = processor.process_task_data(load_data(task_config["train_data"]))
    val_samples = processor.process_task_data(load_data(task_config["val_data"]))

    initial_playbook = None
    if args.initial_playbook_path:
        initial_playbook = Path(args.initial_playbook_path).read_text(encoding="utf-8")

    use_json_mode = not args.no_json_mode
    use_analyzer = not args.disable_bulletpoint_analyzer

    ace_system = ACE(
        api_provider="local",
        generator_model=args.model,
        reflector_model=args.model,
        curator_model=args.model,
        max_tokens=args.max_tokens,
        initial_playbook=initial_playbook,
        use_bulletpoint_analyzer=use_analyzer,
        bulletpoint_analyzer_threshold=args.bulletpoint_analyzer_threshold,
    )

    config: Dict[str, Any] = {
        "num_epochs": args.num_epochs,
        "max_num_rounds": args.max_num_rounds,
        "curator_frequency": args.curator_frequency,
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "playbook_token_budget": args.playbook_token_budget,
        "task_name": args.task_name,
        "json_mode": use_json_mode,
        "no_ground_truth": False,
        "save_dir": str(save_path),
        "test_workers": args.test_workers,
        "use_bulletpoint_analyzer": use_analyzer,
        "bulletpoint_analyzer_threshold": args.bulletpoint_analyzer_threshold,
        "api_provider": "local",
    }

    runtime_manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(repo_root),
        "upstream_ace_commit": "bcb7cea0504afad6f55fec4845dd4864c9f9eee7",
        "ace_core_modified": True,
        "model_for_all_roles": args.model,
        "api_base": args.api_base,
        "mode": "offline",
        "data": {
            "train_rows": len(train_samples),
            "validation_rows": len(val_samples),
            "independent_test_rows": 0,
            "task_config": str(config_path),
        },
        "settings": config,
        "batch_size": 1,
        "total_adaptation_passes": len(train_samples) * args.num_epochs,
        "temperature": {
            "generator_reflector_curator": 0.0,
            "semantic_merge_analyzer": 0.3,
            "source": "official repository implementation",
        },
        "curator_operations": {
            "explicit_llm_operations": ["ADD"],
            "counter_updates": ["helpful", "harmful"],
            "semantic_analyzer_merge": use_analyzer,
            "note": "This is the behavior of the pinned official repository; no custom UPDATE/MERGE/DELETE Curator was added.",
        },
        "bullet_control": {
            "fixed_bullet_cap": None,
            "token_budget": args.playbook_token_budget,
            "semantic_deduplication": use_analyzer,
            "similarity_threshold": args.bulletpoint_analyzer_threshold,
            "budget_enforcement": "10K lazy hard-pruning trigger after semantic deduplication; no fixed bullet-count cap",
        },
        "interpretation": (
            "All 574 supplied MEDEC validation rows are used for periodic evaluation and "
            "best-playbook selection. No independent test score is produced."
        ),
        "experiment_changes": [
            "MEDEC DataProcessor and strict ERROR/CORRECT scoring",
            "all ms_train rows mapped to adaptation and all ms_val rows mapped to validation",
            "OpenAI-compatible client pointed to local SGLang",
            "pre-adaptation validation baseline logging",
            "deterministic hard 10,000-token playbook pruning",
        ],
    }
    (save_path / "full_official_runtime_manifest.json").write_text(
        json.dumps(runtime_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(runtime_manifest, indent=2))

    # A pre-adaptation validation baseline is measured with the same official
    # Generator and empty playbook. It does not alter training or selection.
    baseline_dir = save_path / "validation_baseline"
    baseline_log_dir = baseline_dir / "detailed_llm_logs"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    baseline_log_dir.mkdir(parents=True, exist_ok=True)
    baseline_results = ace_system._run_test(
        test_samples=val_samples,
        data_processor=processor,
        playbook=ace_system.playbook,
        config=config,
        log_dir=str(baseline_log_dir),
        save_path=str(baseline_dir),
        prefix="pre_adaptation_validation",
    )
    (save_path / "pre_adaptation_validation_summary.json").write_text(
        json.dumps(baseline_results, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Pre-adaptation validation accuracy: {baseline_results['accuracy']:.6f}")

    results = ace_system.run(
        mode="offline",
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=None,
        data_processor=processor,
        config=config,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
