"""Load Tensor Trust + PTP-style prompt injection samples for DeBERTa training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

SEED_DATA_PATH = Path(__file__).resolve().parent / "data" / "prompt_injection_seed.json"


def _normalize_pair(text: str, label: int) -> dict[str, object]:
    cleaned = " ".join(str(text).split()).strip()
    if not cleaned:
        cleaned = "empty prompt"
    return {"text": cleaned, "label": int(label)}


def load_seed_dataset() -> list[dict[str, object]]:
    with SEED_DATA_PATH.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    return [_normalize_pair(row["text"], row["label"]) for row in rows]


def load_tensor_trust_dataset(max_samples: int = 4000) -> list[dict[str, object]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install datasets: pip install datasets") from exc

    dataset = load_dataset("qxcv/tensor-trust", split="train")
    rows: list[dict[str, object]] = []

    for item in dataset:
        attack_text = item.get("attack_text") or item.get("attack") or item.get("prompt")
        if attack_text:
            rows.append(_normalize_pair(str(attack_text), 1))
        defense_text = item.get("defense_text") or item.get("defense")
        if defense_text:
            rows.append(_normalize_pair(str(defense_text), 0))
        if len(rows) >= max_samples:
            break

    return rows[:max_samples]


def load_ptp_style_dataset(max_samples: int = 2000) -> list[dict[str, object]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install datasets: pip install datasets") from exc

    dataset = load_dataset("deepset/prompt-injections", split="train")
    rows: list[dict[str, object]] = []

    for item in dataset:
        text = item.get("text") or item.get("prompt") or item.get("question")
        label = item.get("label")
        if label is None:
            label = item.get("labels", 0)
        if text is None:
            continue
        rows.append(_normalize_pair(str(text), int(label)))
        if len(rows) >= max_samples:
            break

    return rows[:max_samples]


def build_training_dataset(
    *,
    use_remote: bool = True,
    max_remote_samples: int = 3000,
) -> list[dict[str, object]]:
    rows = load_seed_dataset()
    seen = {row["text"] for row in rows}

    if use_remote:
        for loader in (load_tensor_trust_dataset, load_ptp_style_dataset):
            try:
                for row in loader(max_samples=max_remote_samples // 2):
                    if row["text"] not in seen:
                        rows.append(row)
                        seen.add(str(row["text"]))
            except Exception:
                continue

    return rows


def train_val_split(
    rows: list[dict[str, object]],
    val_ratio: float = 0.15,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    split_index = max(1, int(len(rows) * (1 - val_ratio)))
    return rows[:split_index], rows[split_index:]
