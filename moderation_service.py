import asyncio
from typing import Optional
from models import ModerationRequest, ModerationResult, ViolationType
from mock_clients import LLMModeratorClient


class ModerationService:
    """
    Content moderation service using GPT via LLMModeratorClient.

    The LLM:
    - Reasons step-by-step (chain-of-thought) before deciding
    - Returns is_safe, violation_type, per-category confidence scores, and reasoning
    - Is explicitly steered away from known false positive and false negative patterns
    """

    def __init__(self, openai_key: str, anthropic_key: str = "", model: str = "gpt-4o-mini"):
        self.llm_client = LLMModeratorClient(api_key=openai_key, model=model)

    async def moderate_content(self, request: ModerationRequest) -> ModerationResult:
        """Moderate content using GPT."""
        result = await self.llm_client.analyze(request.content)

        # Map LLM violation_type string → ViolationType enum
        violation_type = ViolationType(result.get("violation_type", "none"))

        # Ensure all four categories are present with a default of 0.0
        raw_scores = result.get("confidence_scores", {})
        confidence_scores = {
            "hate_speech":    float(raw_scores.get("hate_speech", 0.0)),
            "violence":       float(raw_scores.get("violence", 0.0)),
            "adult_content":  float(raw_scores.get("adult_content", 0.0)),
            "spam":           float(raw_scores.get("spam", 0.0)),
        }

        return ModerationResult(
            is_safe=bool(result.get("is_safe", True)),
            violation_type=violation_type,
            confidence_scores=confidence_scores,
            reasoning=result.get("reasoning", ""),
            provider="openai-gpt",
        )
