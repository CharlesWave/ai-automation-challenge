from pydantic import BaseModel, Field
from typing import Optional, Dict
from enum import Enum


class ViolationType(str, Enum):
    HATE_SPEECH = "hate_speech"
    VIOLENCE = "violence"
    ADULT_CONTENT = "adult_content"
    SPAM = "spam"
    NONE = "none"


class ModerationRequest(BaseModel):
    """Request model for content moderation"""
    content: str = Field(..., min_length=1)
    creator_id: str
    video_id: Optional[str] = None


class ModerationResult(BaseModel):
    """Structured AI moderation result"""
    is_safe: bool
    violation_type: ViolationType
    confidence_scores: Dict[str, float] = Field(
        ...,
        description="Per-category confidence scores: hate_speech, violence, adult_content, spam"
    )
    reasoning: str
    provider: str  # e.g. "openai-gpt"


class ModerationResponse(BaseModel):
    """API response model"""
    video_id: Optional[str]
    moderation: ModerationResult
    processing_time_ms: float
