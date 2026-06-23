"""Export the fine-tuned DeBERTa checkpoint to ONNX for Layer 2 inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "deberta-shield"
DEFAULT_ONNX = ROOT / "models" / "classifier.onnx"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DeBERTa shield model to ONNX")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint)
    model.eval()

    dummy = tokenizer(
        "export sanity check prompt",
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=args.max_length,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(args.output),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "logits": {0: "batch"},
        },
        opset_version=14,
    )

    print(f"Exported ONNX model to {args.output}")


if __name__ == "__main__":
    main()
