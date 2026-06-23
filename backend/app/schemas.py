from pydantic import BaseModel


class ChatPayload(BaseModel):
    message: str
    model: str = "llama-3.1-8b-instant"
    user_intent: str = "General conversational response and AI assistance"
    untrusted_source_data: str | None = None
    session_id: str | None = None
    human_approval_confirmed: bool = False


class PromptRequest(BaseModel):
    user_prompt: str
    user_intent: str
    trace_id: str | None = None
