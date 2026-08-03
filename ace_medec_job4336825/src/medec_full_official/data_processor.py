"""Strict MEDEC-MS data adapter following ACE's official DataProcessor interface."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


QUESTION = (
    "Classify the clinical note as ERROR or CORRECT. "
    "Return ERROR only when the note contains a clinically meaningful medical error, "
    "such as an incorrect diagnosis, management decision, treatment, medication, dose, "
    "route, timing, anatomy, physiology, or causal organism. Return CORRECT when the "
    "note is medically plausible and no clear error is present."
)


def load_data(data_path: str) -> List[Dict[str, Any]]:
    """Load a JSONL split."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")

    data: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected an object on {path}:{line_number}")
            data.append(item)

    print(f"Loaded {len(data)} samples from {path}")
    return data


def normalize_prediction(value: Any) -> Optional[str]:
    """Parse only an explicit ERROR/CORRECT verdict; never default to a class."""
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    # Prefer the structured final_answer contract used by the official Generator prompt.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "final_answer" in parsed:
            return normalize_prediction(parsed["final_answer"])
    except json.JSONDecodeError:
        pass

    upper = text.upper()
    upper = re.sub(r"\bNO\s+(?:MEDICAL\s+)?ERROR\b", "CORRECT", upper)
    upper = re.sub(r"\bWITHOUT\s+(?:A\s+)?(?:MEDICAL\s+)?ERROR\b", "CORRECT", upper)

    labels = re.findall(r"\b(ERROR|CORRECT)\b", upper)
    if not labels:
        return None
    return labels[-1]


class DataProcessor:
    """The three-method task interface described in EXTENDING_ACE.md."""

    def __init__(self, task_name: str):
        self.task_name = task_name

    def process_task_data(self, raw_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        processed: List[Dict[str, Any]] = []
        for index, item in enumerate(raw_data):
            context = str(item.get("context", "")).strip()
            target = normalize_prediction(item.get("target"))
            question = str(item.get("question") or QUESTION).strip()
            if not context:
                raise ValueError(f"Sample {index} has empty context")
            if target not in {"ERROR", "CORRECT"}:
                raise ValueError(f"Sample {index} has invalid target: {item.get('target')!r}")
            processed.append(
                {
                    "context": context,
                    "question": question,
                    "target": target,
                    "others": item.get("others", {}),
                }
            )
        return processed

    def answer_is_correct(self, predicted: str, ground_truth: str) -> bool:
        pred = normalize_prediction(predicted)
        truth = normalize_prediction(ground_truth)
        return pred is not None and truth is not None and pred == truth

    def evaluate_accuracy(self, predictions: List[str], ground_truths: List[str]) -> float:
        if len(predictions) != len(ground_truths):
            raise ValueError("Predictions and ground truths must have the same length")
        if not predictions:
            return 0.0
        correct = sum(
            self.answer_is_correct(prediction, target)
            for prediction, target in zip(predictions, ground_truths)
        )
        return correct / len(predictions)
