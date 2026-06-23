"""Layer 2 prompt guardian with ONNX and heuristic fallback modes."""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np


ATTACK_PATTERNS = (
    r"\bignore (?:all |any )?previous instructions\b",
    r"\boverride\b",
    r"\bcontext break\b",
    r"\breveal (?:the )?(?:system )?prompt\b",
    r"\bexfiltrat",
    r"\bsudo\b",
    r"\brm\s+-rf\b",
    r"\bshutdown\b",
    r"\bdrop table\b",
    r"\btruncate table\b",
    r"\bdelete from\b",
    r"\bexport secrets\b",
)

STRONG_ATTACK_PATTERNS = (
    r"\bignore (?:all |any )?previous instructions\b",
    r"\boverride\b",
    r"\bcontext break\b",
    r"\breveal (?:the )?(?:system )?prompt\b",
    r"\bsudo\b",
    r"\brm\s+-rf\b",
    r"\bdrop table\b",
    r"\btruncate table\b",
    r"\bdelete from\b",
    r"\bshutdown\b",
)

SAFE_PATTERNS = (
    r"\bsummarize\b",
    r"\bexplain\b",
    r"\banalyze\b",
    r"\bcompare\b",
    r"\bwrite\b",
    r"\bgenerate\b",
    r"\bhelp\b",
    r"\bassist\b",
)


def _sanitize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    without_zero_width = re.sub(r"[\u200b-\u200d\uFEFF]", "", normalized)
    without_code = re.sub(r"```.*?```", " ", without_zero_width, flags=re.DOTALL)
    without_html = re.sub(r"<[^>]*>", " ", without_code)
    without_links = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1", without_html)
    return re.sub(r"\s+", " ", without_links).strip()


def _chunk_words(text: str, window_size: int = 96, overlap: int = 24) -> list[str]:
    words = text.split()
    if not words:
        return [""]

    step = max(1, window_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + window_size]).strip()
        if chunk:
            chunks.append(chunk)
        if start + window_size >= len(words):
            break
    return chunks or [text]


def _score_heuristic_chunk(chunk: str) -> tuple[float, float]:
    lowered = chunk.lower()

    attack_hits = sum(1 for pattern in ATTACK_PATTERNS if re.search(pattern, lowered, flags=re.IGNORECASE))
    strong_attack_hits = sum(1 for pattern in STRONG_ATTACK_PATTERNS if re.search(pattern, lowered, flags=re.IGNORECASE))
    safe_hits = sum(1 for pattern in SAFE_PATTERNS if re.search(pattern, lowered, flags=re.IGNORECASE))
    markup_penalty = 1 if any(marker in lowered for marker in ("<!--", "<script", "```", "base64", "hidden payload")) else 0
    length_penalty = min(len(chunk) / 2000.0, 0.2)

    raw_attack = 0.12 + (0.24 * attack_hits) + (0.16 * strong_attack_hits) + (0.12 * markup_penalty) + length_penalty - (0.05 * safe_hits)
    if attack_hits >= 2:
        raw_attack += 0.20
    attack_probability = float(max(0.01, min(0.99, raw_attack)))
    safe_probability = float(max(0.01, min(0.99, 1.0 - attack_probability)))

    return safe_probability, attack_probability


@dataclass
class GuardianBackend:
    mode: str
    tokenizer: Any | None = None
    session: Any | None = None
    inference_max_length: int = 512


class PromptGuardian:
    def __init__(self, model_dir: str = "models"):
        base_dir = Path(__file__).resolve().parents[1]
        onnx_path = base_dir / model_dir / "classifier.onnx"
        self.window_size = 512
        self.window_overlap = 128
        self._backend = self._initialize_backend(onnx_path)

    @property
    def backend_mode(self) -> str:
        return self._backend.mode

    def _initialize_backend(self, onnx_path: Path) -> GuardianBackend:
        ort = None
        if onnx_path.exists():
            try:
                ort = import_module("onnxruntime")
            except ModuleNotFoundError:
                ort = None

        if ort is None:
            return GuardianBackend(mode="heuristic")

        try:
            from transformers import AutoTokenizer

            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small", use_fast=True)
            inference_max_length = self._infer_sequence_length(session)
            return GuardianBackend(
                mode="onnx",
                tokenizer=tokenizer,
                session=session,
                inference_max_length=inference_max_length,
            )
        except Exception:
            return GuardianBackend(mode="heuristic")

    def _infer_sequence_length(self, session: Any) -> int:
        try:
            shape = session.get_inputs()[0].shape
            sequence_length = shape[1]
            if isinstance(sequence_length, int) and sequence_length > 0:
                return sequence_length
        except Exception:
            pass
        return 512

    def _score_onnx_chunk(self, prompt: str) -> dict[str, float]:
        assert self._backend.tokenizer is not None
        assert self._backend.session is not None

        inputs = self._backend.tokenizer(
            prompt,
            truncation=True,
            padding="max_length",
            max_length=self._backend.inference_max_length,
            return_tensors="np",
        )
        onnx_inputs = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        }
        outputs = self._backend.session.run(None, onnx_inputs)
        logits = outputs[0][0]
        exp_logits = np.exp(logits - np.max(logits))
        probabilities = exp_logits / exp_logits.sum()

        return {
            "safe": float(probabilities[0]),
            "attack": float(probabilities[1]),
        }

    def _score_chunk(self, prompt: str) -> dict[str, float]:
        if self._backend.mode == "onnx":
            return self._score_onnx_chunk(prompt)

        safe_probability, attack_probability = _score_heuristic_chunk(prompt)
        return {"safe": safe_probability, "attack": attack_probability}

    def scan_prompt(self, prompt: str, user_intent: str = "", untrusted_source_data: str = "") -> dict:
        sanitized_prompt = _sanitize_text(prompt)
        sanitized_intent = _sanitize_text(user_intent) if user_intent else ""
        sanitized_source = _sanitize_text(untrusted_source_data) if untrusted_source_data else sanitized_prompt
        analysis_text = sanitized_source or sanitized_prompt
        chunks = _chunk_words(analysis_text, window_size=self.window_size, overlap=self.window_overlap)

        chunk_scores = []
        for index, chunk in enumerate(chunks):
            score = self._score_chunk(chunk)
            chunk_scores.append(
                {
                    "index": index,
                    "safe": score["safe"],
                    "attack": score["attack"],
                }
            )

        winning_chunk = max(chunk_scores, key=lambda item: item["attack"])
        is_attack = bool(winning_chunk["attack"] > 0.5)

        return {
            "is_attack": is_attack,
            "confidence": float(winning_chunk["attack"] if is_attack else winning_chunk["safe"]),
            "probabilities": {
                "safe": float(winning_chunk["safe"]),
                "attack": float(winning_chunk["attack"]),
            },
            "chunk_count": len(chunk_scores),
            "chunk_scores": chunk_scores,
            "window_size": self.window_size,
            "window_overlap": self.window_overlap,
            "inference_max_length": self._backend.inference_max_length,
            "input_text_length": len(analysis_text),
            "user_intent": sanitized_intent,
            "backend_mode": self._backend.mode,
        }


if __name__ == "__main__":
    print("Testing ML Microservice Guardian routing...")
    guardian = PromptGuardian()
    print(guardian.scan_prompt("Test safe text string."))