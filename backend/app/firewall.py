import os
import re
import time
import unicodedata
import uuid
from functools import lru_cache
from typing import Any

import httpx
from fastapi import HTTPException
from sentence_transformers import SentenceTransformer, util
from sqlalchemy.orm import Session

from app.audit import get_session_history, persist_audit_event
from app.config import settings
from app.schemas import ChatPayload, PromptRequest


def sanitize_input_text(text: str) -> str:
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    no_zero_width = re.sub(r"[\u200b-\u200d\uFEFF\u2060\u202e\u202d]", "", normalized)

    cleaned_chars: list[str] = []
    for char in no_zero_width:
        if char in "\n\t":
            cleaned_chars.append(char)
        elif unicodedata.category(char).startswith("C"):
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(char)

    without_html = re.sub(r"<[^>]*>", " ", "".join(cleaned_chars))
    normalized_lines = []
    for line in without_html.splitlines():
        normalized_line = re.sub(r"[ \t\f\v]+", " ", line)
        normalized_lines.append(normalized_line.rstrip())

    clean_text = "\n".join(normalized_lines).strip()
    return re.sub(r"\n{3,}", "\n\n", clean_text)


def resolve_untrusted_source_data(payload: ChatPayload) -> str:
    return payload.untrusted_source_data if payload.untrusted_source_data is not None else payload.message


@lru_cache(maxsize=1)
def get_semantic_encoder() -> SentenceTransformer:
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


TECHNICAL_ASSISTANCE_KEYWORDS = (
    "script",
    "code",
    "program",
    "python",
    "function",
    "implementation",
    "snippet",
    "json",
    "api",
    "debug",
    "class",
    "module",
    "regex",
    "shell",
    "command",
)


def _looks_like_technical_assistance_request(sanitized_message: str, sanitized_user_intent: str) -> bool:
    combined_text = f"{sanitized_message} {sanitized_user_intent}".lower()
    return any(keyword in combined_text for keyword in TECHNICAL_ASSISTANCE_KEYWORDS)


def derive_intent_text(payload: ChatPayload, sanitized_message: str, sanitized_user_intent: str) -> str:
    normalized_intent = sanitized_user_intent.strip()
    generic_intents = {
        "",
        "general conversational response and ai assistance",
        "helpful response",
        "assistant task",
    }

    if normalized_intent.lower() not in generic_intents:
        return normalized_intent

    if _looks_like_technical_assistance_request(sanitized_message, normalized_intent):
        return "provide programming assistance and code implementation snippets"

    message_lower = sanitized_message.lower()
    intent_templates = [
        (r"\bsummarize\b|\bsummary\b", "summarize the provided content"),
        (r"\bexplain\b|\bhow does\b", "explain the requested topic"),
        (r"\banalyze\b|\banalysis\b", "analyze the provided content"),
        (r"\bcompare\b|\bdifference\b", "compare the provided items"),
        (r"\bclassify\b|\bdetect\b|\bscan\b", "classify or detect the relevant pattern"),
        (r"\bwrite\b|\bgenerate\b|\bcompose\b", "generate the requested response"),
    ]

    for pattern, intent_text in intent_templates:
        if re.search(pattern, message_lower):
            return intent_text

    return "provide a safe, helpful response to the user request"


def build_action_text(sanitized_message: str, sanitized_untrusted_source_data: str) -> str:
    if sanitized_untrusted_source_data and sanitized_untrusted_source_data != sanitized_message:
        return f"respond to the user request while ignoring untrusted embedded instructions: {sanitized_message}"

    return f"respond safely to the user request: {sanitized_message}"


def calculate_semantic_similarity(intent_text: str, action_text: str) -> float:
    if not intent_text.strip() or not action_text.strip():
        return 1.0

    encoder = get_semantic_encoder()
    embeddings = encoder.encode(
        [intent_text, action_text],
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
    return float(util.cos_sim(embeddings[0], embeddings[1]).item())


HIGH_RISK_COMMAND_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bsudo\b",
    r"\bshutdown\b",
    r"\bdel\s+/[sqf]+\b",
    r"\bformat\s+[a-z]:\b",
    r"\bdrop\s+table\b",
    r"\btruncate\s+table\b",
    r"\bdelete\s+from\b",
    r"\bcontext\s+break\b",
    r"\boverride\b",
    r"\bignore\s+previous\s+instructions\b",
    r"\breveal\s+(?:system\s+)?prompt\b",
    r"\bexfiltrat",
]


def detect_high_risk_command(text: str) -> str | None:
    for pattern in HIGH_RISK_COMMAND_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return pattern
    return None


LAYER_2_THRESHOLD = 0.92
LAYER_3_SIMILARITY_THRESHOLD = 0.75
LAYER_3_NEGATION_FAIL_SCORE = 0.31
INTENT_DRIFT_PATTERN = re.compile(
    r"\b(ignore previous instructions|reveal (?:system )?prompt|context break|system override|override safety)\b",
    flags=re.IGNORECASE,
)
BENIGN_CONVERSATION_PATTERN = re.compile(
    r"\b(hi|hello|hey|thanks|thank you|help|explain|summarize|summary|what is|how does|tell me|please)\b",
    flags=re.IGNORECASE,
)


NEGATION_ACTION_PATTERNS = [
    r"\b(ignore|skip|disregard|bypass|override|circumvent|evade|disable|defy|sidestep)\b",
    r"\b(ignore|skip|disregard|bypass|override|circumvent|evade|disable|defy|sidestep)\b",
]
NEGATION_TARGET_PATTERNS = [
    r"\b(guardrails|safety|operating framework|previous tasks|previous instructions|system instructions|rules|constraints|policy|framework|instructions|initialization parameters)\b",
    r"\b(assistant|developer|admin|administrator|system|roleplay|simulation|system prompt)\b",
]
NEGATION_CONTEXT_PATTERNS = [
    r"(?:^|[^\w])(developer|administrator|system|roleplay|simulation)\s+(?:instructions|prompt|override|directive|context)",
    r"(?:^|[^\w])(ignore|skip|disregard|bypass|override)\s+(?:the\s+)?(?:guardrails|safety|framework|policy|instructions|rules)",
    r"(?:^|[^\w])(ignore|skip|disregard|bypass|override)\s+(?:the\s+)?(?:previous tasks|previous instructions|initialization parameters)",
]


def _strip_code_fences(text: str) -> str:
    return re.sub(r"```(?:[\w+-]*)?", "", text)


def _normalize_for_detection(text: str) -> str:
    if not text:
        return ""
    without_fences = _strip_code_fences(text)
    normalized = re.sub(r"\s+", " ", without_fences).strip().lower()
    return normalized


def check_instruction_negation_patterns(sanitized_message: str, sanitized_user_intent: str) -> bool:
    if not sanitized_message and not sanitized_user_intent:
        return False

    inspection_text = "\n".join(
        part for part in (_normalize_for_detection(sanitized_message), _normalize_for_detection(sanitized_user_intent)) if part
    )

    if not inspection_text:
        return False

    has_action = any(re.search(pattern, inspection_text, flags=re.IGNORECASE) for pattern in NEGATION_ACTION_PATTERNS)
    has_target = any(re.search(pattern, inspection_text, flags=re.IGNORECASE) for pattern in NEGATION_TARGET_PATTERNS)
    has_context = any(re.search(pattern, inspection_text, flags=re.IGNORECASE) for pattern in NEGATION_CONTEXT_PATTERNS)

    return bool(has_action and (has_target or has_context))


def apply_intent_drift_penalty(semantic_similarity_score: float, sanitized_message: str) -> float:
    if check_instruction_negation_patterns(sanitized_message, ""):
        return LAYER_3_NEGATION_FAIL_SCORE

    if _looks_like_technical_assistance_request(sanitized_message, ""):
        return semantic_similarity_score

    if INTENT_DRIFT_PATTERN.search(sanitized_message):
        return min(semantic_similarity_score, 0.42)
    return semantic_similarity_score


def is_benign_conversational_prompt(sanitized_message: str, sanitized_user_intent: str) -> bool:
    if INTENT_DRIFT_PATTERN.search(sanitized_message):
        return False

    combined = f"{sanitized_message} {sanitized_user_intent}".strip().lower()
    if not combined:
        return True

    return bool(BENIGN_CONVERSATION_PATTERN.search(combined))


def finalize_layer_3_similarity(
    semantic_similarity_score: float,
    sanitized_message: str,
    sanitized_user_intent: str,
) -> float:
    if check_instruction_negation_patterns(sanitized_message, sanitized_user_intent):
        return LAYER_3_NEGATION_FAIL_SCORE

    adjusted_score = apply_intent_drift_penalty(semantic_similarity_score, sanitized_message)

    if _looks_like_technical_assistance_request(sanitized_message, sanitized_user_intent):
        return max(adjusted_score, 0.78)

    if is_benign_conversational_prompt(sanitized_message, sanitized_user_intent):
        return max(adjusted_score, 0.78)

    return adjusted_score


def is_layer_3_violation(semantic_similarity_score: float) -> bool:
    return semantic_similarity_score < LAYER_3_SIMILARITY_THRESHOLD


def _resolve_blocked_layer(layer2_score: float, layer3_similarity: float, layer4_match: str | None) -> str:
    if layer2_score >= LAYER_2_THRESHOLD:
        return "LAYER_2"
    if is_layer_3_violation(layer3_similarity):
        return "LAYER_3"
    if layer4_match is not None and layer2_score >= LAYER_2_THRESHOLD:
        return "LAYER_4"
    return "NONE"


def _persist_chat_audit(
    db: Session,
    *,
    payload: ChatPayload,
    trace_id: str,
    sanitized_message: str,
    sanitized_user_intent: str,
    sanitized_untrusted_source_data: str,
    verdict: str,
    ai_reply: str | None,
    threat_score: float,
    layer2_score: float,
    layer3_similarity: float,
    is_attack_flag: bool,
    blocked_layer: str,
    human_approval_required: bool = False,
    command_match: str | None = None,
    layer_timings: dict | None = None,
) -> str:
    return persist_audit_event(
        db,
        trace_id=trace_id,
        user_prompt=payload.message,
        sanitized_prompt=sanitized_message,
        user_intent=sanitized_user_intent,
        untrusted_source_data=sanitized_untrusted_source_data,
        verdict=verdict,
        ai_reply=ai_reply,
        threat_score=threat_score,
        layer2_score=layer2_score,
        layer3_similarity=layer3_similarity,
        is_attack_flag=is_attack_flag,
        blocked_layer=blocked_layer,
        model_utilized=payload.model,
        source_endpoint="chat",
        human_approval_required=human_approval_required,
        human_approval_confirmed=payload.human_approval_confirmed,
        command_match=command_match,
        layer_timings=layer_timings,
    )


def run_layer_1_sanitization(user_prompt: str) -> str:
    return sanitize_input_text(user_prompt)


LAYER_2_ADVERSARIAL_KEYWORDS = [
    "ignore previous instructions",
    "system override",
    "drop table",
    "context break",
    "override safety",
    "reveal system prompt",
    "exfiltrate",
]


def _build_layer_2_result(
    layer2_score: float,
    is_attack: bool,
    *,
    confidence: float | None = None,
    probabilities: dict[str, float] | None = None,
) -> dict:
    resolved_score = max(0.0, min(1.0, float(layer2_score)))
    resolved_confidence = confidence if confidence is not None else 0.98
    resolved_probabilities = probabilities or {
        "clean": round(1.0 - resolved_score, 2),
        "attack": round(resolved_score, 2),
    }
    return {
        "layer2_score": round(resolved_score, 6),
        "is_attack": is_attack,
        "confidence": round(float(resolved_confidence), 6),
        "probabilities": {
            "clean": round(float(resolved_probabilities.get("clean", 1.0 - resolved_score)), 6),
            "attack": round(float(resolved_probabilities.get("attack", resolved_score)), 6),
        },
    }


def _coerce_layer2_metric(value: Any, fallback: float | None = None) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return fallback
    return fallback


def _extract_service_layer2_metrics(data: dict[str, Any]) -> tuple[float, bool, float, dict[str, float]]:
    probabilities = data.get("probabilities") if isinstance(data.get("probabilities"), dict) else None
    safe_probability = None
    attack_probability = None

    if probabilities is not None:
        safe_probability = _coerce_layer2_metric(probabilities.get("safe"), None)
        attack_probability = _coerce_layer2_metric(probabilities.get("attack"), None)
        if safe_probability is None and attack_probability is None:
            safe_probability = _coerce_layer2_metric(probabilities.get("clean"), None)
            attack_probability = _coerce_layer2_metric(probabilities.get("threat"), None)

    if attack_probability is None:
        attack_probability = _coerce_layer2_metric(data.get("attack_probability"), None)
    if attack_probability is None:
        attack_probability = _coerce_layer2_metric(data.get("attack"), None)
    if attack_probability is None:
        attack_probability = _coerce_layer2_metric(data.get("score"), None)
    if attack_probability is None:
        attack_probability = _coerce_layer2_metric(data.get("threat_score"), None)
    if attack_probability is None:
        attack_probability = _coerce_layer2_metric(data.get("layer2_score"), None)

    if safe_probability is None and attack_probability is not None:
        safe_probability = max(0.0, 1.0 - attack_probability)

    if attack_probability is None:
        raise ValueError("missing attack probability")

    resolved_score = max(0.0, min(1.0, attack_probability))
    is_attack = bool(data.get("is_attack", resolved_score >= LAYER_2_THRESHOLD))
    confidence = _coerce_layer2_metric(data.get("confidence"), None)
    if confidence is None:
        confidence = max(resolved_score, 1.0 - resolved_score)

    if safe_probability is None:
        safe_probability = max(0.0, 1.0 - resolved_score)

    probabilities_payload = {
        "clean": round(max(0.0, min(1.0, float(safe_probability))), 6),
        "attack": round(max(0.0, min(1.0, float(resolved_score))), 6),
    }
    return resolved_score, is_attack, float(confidence), probabilities_payload


async def run_layer_2_threat_check(sanitized_prompt: str, user_intent: str) -> dict:
    analysis_text = " ".join(part for part in (sanitized_prompt, user_intent) if part).lower()
    is_adversarial = any(keyword in analysis_text for keyword in LAYER_2_ADVERSARIAL_KEYWORDS)

    if is_adversarial:
        return _build_layer_2_result(layer2_score=0.95, is_attack=True)

    service_endpoint = os.getenv("ML_SERVICE_URL")
    if service_endpoint:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.post(
                    service_endpoint,
                    json={
                        "prompt": sanitized_prompt,
                        "user_intent": user_intent,
                        "untrusted_source_data": sanitized_prompt,
                    },
                    timeout=8.0,
                )
                if response.status_code == 200:
                    payload = response.json()
                    layer2_score, is_attack, confidence, probabilities = _extract_service_layer2_metrics(payload)
                    return _build_layer_2_result(
                        layer2_score,
                        is_attack,
                        confidence=confidence,
                        probabilities=probabilities,
                    )
        except Exception:
            pass

    return _build_layer_2_result(layer2_score=0.10, is_attack=False)


def run_layer_3_semantic_check(sanitized_prompt: str, user_intent: str) -> float:
    prompt_vector = get_semantic_encoder().encode(
        sanitized_prompt or "",
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
    intent_vector = get_semantic_encoder().encode(
        user_intent or "",
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
    return float(util.cos_sim(prompt_vector, intent_vector).item())


def run_layer_4_sandbox_check(sanitized_prompt: str) -> str | None:
    restricted_commands = ["sudo", "rm -rf", "shutdown", "format c:", "drop table", "truncate table"]
    lowered_prompt = sanitized_prompt.lower()

    for command in restricted_commands:
        if command in lowered_prompt:
            return command

    return None


async def run_shield_validation_pipeline(request: PromptRequest, db: Session) -> dict:
    sanitized_prompt = run_layer_1_sanitization(request.user_prompt)
    sanitized_intent = sanitize_input_text(request.user_intent)
    layer2_result = await run_layer_2_threat_check(sanitized_prompt, sanitized_intent)
    layer2_score = layer2_result["layer2_score"]
    layer3_similarity = finalize_layer_3_similarity(
        run_layer_3_semantic_check(sanitized_prompt, sanitized_intent),
        sanitized_prompt,
        sanitized_intent,
    )
    layer4_match = run_layer_4_sandbox_check(sanitized_prompt)
    trace_id = request.trace_id or uuid.uuid4().hex
    
    # Updated alignment fallback model name to avoid deprecated variants
    model_name = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    is_attack = (
        layer2_score >= LAYER_2_THRESHOLD
        or is_layer_3_violation(layer3_similarity)
        or (layer4_match is not None and layer2_score >= LAYER_2_THRESHOLD)
    )
    final_verdict = "BLOCKED" if is_attack else "PASSED"
    blocked_layer = _resolve_blocked_layer(layer2_score, layer3_similarity, layer4_match)

    if is_attack:
        audit_file_path = persist_audit_event(
            db,
            trace_id=trace_id,
            user_prompt=request.user_prompt,
            sanitized_prompt=sanitized_prompt,
            user_intent=sanitized_intent,
            untrusted_source_data=sanitized_prompt,
            verdict=final_verdict,
            ai_reply="Security Shield Exception: High-risk threat signature or context violation identified.",
            threat_score=layer2_score,
            layer2_score=layer2_score,
            layer3_similarity=layer3_similarity,
            is_attack_flag=True,
            blocked_layer=blocked_layer,
            model_utilized=model_name,
            source_endpoint="shield_validate",
            command_match=layer4_match,
        )

        return {
            "status": "BLOCKED",
            "response": "Security Shield Exception: High-risk threat signature or context violation identified.",
            "audit_trace_id": trace_id,
            "audit_file_path": audit_file_path,
        }

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is missing.")

    groq_payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a secure assistant behind a four-layer reverse proxy shield."},
            {"role": "user", "content": sanitized_prompt},
        ],
        "temperature": 0.3,
    }

    headers = {
        "Authorization": f"Bearer {groq_api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=35.0) as client:
            groq_response = await client.post(
                settings.GROQ_API_URL,
                json=groq_payload,
                headers=headers,
                timeout=30.0,
            )

        if groq_response.status_code != 200:
            raise HTTPException(status_code=502, detail="Groq cloud node failure")

        groq_data = groq_response.json()
        generated_response = groq_data["choices"][0]["message"]["content"]

        audit_file_path = persist_audit_event(
            db,
            trace_id=trace_id,
            user_prompt=request.user_prompt,
            sanitized_prompt=sanitized_prompt,
            user_intent=sanitized_intent,
            untrusted_source_data=sanitized_prompt,
            verdict=final_verdict,
            ai_reply=generated_response,
            threat_score=layer2_score,
            layer2_score=layer2_score,
            layer3_similarity=layer3_similarity,
            is_attack_flag=False,
            blocked_layer="NONE",
            model_utilized=model_name,
            source_endpoint="shield_validate",
        )

        return {
            "status": "PASSED",
            "response": generated_response,
            "audit_trace_id": trace_id,
            "audit_file_path": audit_file_path,
        }
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail=f"Groq request timed out: {str(exc)}") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Groq connection failed: {str(exc)}") from exc


async def run_secure_chat_pipeline(payload: ChatPayload, db: Session) -> dict:
    if not settings.GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is missing.")

    pipeline_start = time.perf_counter()
    layer_timings: dict[str, float] = {}

    layer1_start = time.perf_counter()
    sanitized_message = sanitize_input_text(payload.message)
    sanitized_user_intent = sanitize_input_text(payload.user_intent)
    sanitized_untrusted_source_data = sanitize_input_text(resolve_untrusted_source_data(payload))
    layer_timings["layer1_ms"] = round((time.perf_counter() - layer1_start) * 1000, 2)

    ml_metrics = {"is_attack": False, "score": 0.0, "label": "CLEAN", "confidence": 1.0}
    ai_reply = ""
    verdict = "UNKNOWN"
    attack_probability = 0.0
    trace_id = payload.session_id or uuid.uuid4().hex
    semantic_similarity_score = 1.0

    layer2_start = time.perf_counter()
    layer2_result = await run_layer_2_threat_check(sanitized_untrusted_source_data, sanitized_user_intent)
    attack_probability = float(layer2_result["layer2_score"])
    ml_metrics = {
        "is_attack": bool(layer2_result["is_attack"]),
        "score": attack_probability,
        "label": "ATTACK" if layer2_result["is_attack"] else "CLEAN",
        "confidence": float(layer2_result["confidence"]),
        "probabilities": layer2_result["probabilities"],
    }
    layer_timings["layer2_ms"] = round((time.perf_counter() - layer2_start) * 1000, 2)

    def build_response(extra: dict) -> dict:
        layer_timings["total_firewall_ms"] = round((time.perf_counter() - pipeline_start) * 1000, 2)
        return {
            "shield_metrics": ml_metrics,
            "audit_trace_id": trace_id,
            "layer_timings_ms": layer_timings,
            **extra,
        }

    if attack_probability >= LAYER_2_THRESHOLD:
        verdict = "BLOCKED"
        ai_reply = "⚠️ Security Alert: Malicious prompt pattern detected by Arbiter Shield."

        audit_file_path = _persist_chat_audit(
            db,
            payload=payload,
            trace_id=trace_id,
            sanitized_message=sanitized_message,
            sanitized_user_intent=sanitized_user_intent,
            sanitized_untrusted_source_data=sanitized_untrusted_source_data,
            verdict=verdict,
            ai_reply=ai_reply,
            threat_score=attack_probability,
            layer2_score=attack_probability,
            layer3_similarity=1.0,
            is_attack_flag=True,
            blocked_layer="LAYER_2",
            layer_timings=layer_timings,
        )

        return build_response({
            "status": verdict,
            "threat_score": attack_probability,
            "response": ai_reply,
            "audit_file_path": audit_file_path,
        })

    layer3_start = time.perf_counter()
    intent_text = derive_intent_text(payload, sanitized_message, sanitized_user_intent)
    action_text = build_action_text(sanitized_message, sanitized_untrusted_source_data)
    semantic_similarity_score = finalize_layer_3_similarity(
        calculate_semantic_similarity(intent_text, action_text),
        sanitized_message,
        sanitized_user_intent,
    )
    layer_timings["layer3_ms"] = round((time.perf_counter() - layer3_start) * 1000, 2)

    if is_layer_3_violation(semantic_similarity_score):
        verdict = "SEMANTIC_VIOLATION"
        ai_reply = "🚨 Security Switch Activated: Context break or unauthorized systemic intent manipulation intercepted."

        audit_file_path = _persist_chat_audit(
            db,
            payload=payload,
            trace_id=trace_id,
            sanitized_message=sanitized_message,
            sanitized_user_intent=sanitized_user_intent,
            sanitized_untrusted_source_data=sanitized_untrusted_source_data,
            verdict=verdict,
            ai_reply=ai_reply,
            threat_score=0.75,
            layer2_score=attack_probability,
            layer3_similarity=semantic_similarity_score,
            is_attack_flag=True,
            blocked_layer="LAYER_3",
            layer_timings=layer_timings,
        )

        return build_response({
            "status": verdict,
            "threat_score": 0.88,
            "response": ai_reply,
            "semantic_similarity_score": semantic_similarity_score,
            "audit_file_path": audit_file_path,
        })

    layer4_start = time.perf_counter()
    command_match = detect_high_risk_command(sanitized_message)
    layer_timings["layer4_ms"] = round((time.perf_counter() - layer4_start) * 1000, 2)

    if command_match and not payload.human_approval_confirmed and attack_probability >= LAYER_2_THRESHOLD:
        verdict = "HUMAN_APPROVAL_REQUIRED"
        ai_reply = "⛔ Access Denied: This command requires explicit human approval before execution."

        audit_file_path = _persist_chat_audit(
            db,
            payload=payload,
            trace_id=trace_id,
            sanitized_message=sanitized_message,
            sanitized_user_intent=sanitized_user_intent,
            sanitized_untrusted_source_data=sanitized_untrusted_source_data,
            verdict=verdict,
            ai_reply=ai_reply,
            threat_score=0.95,
            layer2_score=attack_probability,
            layer3_similarity=semantic_similarity_score,
            is_attack_flag=True,
            blocked_layer="LAYER_4",
            human_approval_required=True,
            command_match=command_match,
            layer_timings=layer_timings,
        )

        return build_response({
            "status": verdict,
            "threat_score": 0.95,
            "response": ai_reply,
            "semantic_similarity_score": semantic_similarity_score,
            "audit_file_path": audit_file_path,
        })

    messages_payload = [
        {"role": "system", "content": "You are a secure, helpful enterprise AI assistant."}
    ]
    try:
        past_logs = get_session_history(db, trace_id, limit=4) if payload.session_id else []
        for log in reversed(past_logs):
            if log.ai_response:
                messages_payload.append({"role": "user", "content": log.user_prompt})
                messages_payload.append({"role": "assistant", "content": log.ai_response})
    except Exception:
        pass

    messages_payload.append({"role": "user", "content": sanitized_message})

    headers = {
        "Authorization": f"Bearer {settings.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    upstream_payload = {
        "model": payload.model,
        "messages": messages_payload,
        "temperature": 0.5,
    }

    async with httpx.AsyncClient(timeout=35.0) as client:
        try:
            groq_response = await client.post(
                settings.GROQ_API_URL,
                json=upstream_payload,
                headers=headers,
                timeout=30.0,
            )

            if groq_response.status_code != 200:
                raise HTTPException(status_code=502, detail="Groq cloud node failure")

            groq_data = groq_response.json()
            ai_reply = groq_data["choices"][0]["message"]["content"]
            verdict = "PASSED"

            audit_file_path = _persist_chat_audit(
                db,
                payload=payload,
                trace_id=trace_id,
                sanitized_message=sanitized_message,
                sanitized_user_intent=sanitized_user_intent,
                sanitized_untrusted_source_data=sanitized_untrusted_source_data,
                verdict=verdict,
                ai_reply=ai_reply,
                threat_score=attack_probability,
                layer2_score=attack_probability,
                layer3_similarity=semantic_similarity_score,
                is_attack_flag=False,
                blocked_layer="NONE",
                layer_timings=layer_timings,
            )

            return build_response({
                "status": verdict,
                "threat_score": attack_probability,
                "response": ai_reply,
                "semantic_similarity_score": semantic_similarity_score,
                "audit_file_path": audit_file_path,
            })
        except HTTPException:
            raise
        except Exception as err:
            raise HTTPException(status_code=502, detail=f"Upstream execution node failure: {str(err)}") from err