from pydantic import BaseModel
from typing import Optional


class ChatRequest(BaseModel):
    message: str
    cuisine_preference: Optional[str] = None
    dietary_preference: Optional[str] = None
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    awaiting_input: bool = False
    options: Optional[list[str]] = None
    session_id: str
