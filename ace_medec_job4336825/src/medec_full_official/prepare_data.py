"""Convert all MEDEC training and validation rows to official ACE JSONL inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .data_processor import QUESTION


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def first_present(row: Dict[str, str], names: Iterable[str]) -> Optional[str]:
    normalized = {str(key).strip().lower(): value for key, value in row.items()}
    for name in names:
        value = normalized.get(name.strip().lower())
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return None


def label_from_flag(value: Any) -> str:
    text = str(value).strip().upper()
    if text in {"1", "TRUE", "YES", "Y", "ERROR", "ERRONEOUS"}:
        return "ERROR"
    if text in {"0", "FALSE", "NO", "N", "CORRECT", "NO ERROR", "NO_ERROR"}:
        return "CORRECT"
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"Unrecognized Error Flag value: {value!r}") from exc
    if number == 1:
        return "ERROR"
    if number == 0:
        return "CORRECT"
    raise ValueError(f"Unrecognized numeric Error Flag value: {value!r}")


def load_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"No CSV header in {path}")
        for row_number, row in enumerate(reader, start=2):
            text = first_present(row, ["Text", "Sentences", "Clinical Note", "context"])
            flag = first_present(row, ["Error Flag", "error_flag", "label", "target"])
            if text is None or flag is None:
                raise ValueError(
                    f"Missing Text/Sentences or Error Flag at {path}:{row_number}; "
                    f"columns={reader.fieldnames}"
                )
            rows.append(
                {
                    "context": text,
                    "question": QUESTION,
                    "target": label_from_flag(flag),
                    "others": {
                        "text_id": first_present(row, ["Text ID", "text_id", "id"]),
                        "error_type": first_present(row, ["Error Type", "error_type"]),
                        "source_file": str(path),
                        "source_row": row_number,
                    },
                }
            )
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def class_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    return dict(Counter(str(row["target"]) for row in rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ms-train", required=True)
    parser.add_argument("--ms-val", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-train-rows", type=int, default=2189)
    parser.add_argument("--expected-val-rows", type=int, default=574)
    args = parser.parse_args()

    train_source = Path(args.ms_train).resolve()
    val_source = Path(args.ms_val).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_csv(train_source)
    val_rows = load_csv(val_source)
    if len(train_rows) != args.expected_train_rows:
        raise ValueError(
            f"Expected {args.expected_train_rows} MEDEC training rows, found {len(train_rows)}"
        )
    if len(val_rows) != args.expected_val_rows:
        raise ValueError(
            f"Expected {args.expected_val_rows} MEDEC validation rows, found {len(val_rows)}"
        )

    train_path = output_dir / "train_all_2189.jsonl"
    val_path = output_dir / "val_all_574.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)

    task_config = {
        "medec_full_official": {
            "train_data": str(train_path),
            "val_data": str(val_path),
        }
    }
    config_path = output_dir / "task_config.json"
    config_path.write_text(json.dumps(task_config, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "purpose": "Full-data MEDEC offline adaptation using a clean official ACE core",
        "ordering": "all source rows retained in source-file order; official ACE repeats this list for each epoch",
        "source": {
            "ms_train": str(train_source),
            "ms_train_sha256": sha256(train_source),
            "ms_train_rows": len(train_rows),
            "ms_val": str(val_source),
            "ms_val_sha256": sha256(val_source),
            "ms_val_rows": len(val_rows),
        },
        "splits": {
            "adaptation": {
                "path": str(train_path),
                "rows": len(train_rows),
                "class_counts": class_counts(train_rows),
                "sha256": sha256(train_path),
                "note": "Every row in ms_train.csv is used for adaptation.",
            },
            "checkpoint_validation": {
                "path": str(val_path),
                "rows": len(val_rows),
                "class_counts": class_counts(val_rows),
                "sha256": sha256(val_path),
                "note": "Every row in ms_val.csv is used for periodic validation and best-playbook selection.",
            },
            "unused_rows": 0,
            "independent_test": None,
        },
        "interpretation_warning": (
            "There is no independent MEDEC test split in this experiment. The selected best "
            "validation score is not an unbiased test estimate."
        ),
    }
    manifest_path = output_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"Wrote task config: {config_path}")


if __name__ == "__main__":
    main()
