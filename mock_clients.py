"""
Mock API clients (kept for reference) + real LLMModeratorClient for production use.

MockOpenAIClient / MockModerationResult are preserved but no longer wired into
the active moderation path. LLMModeratorClient replaces them.
"""
from typing import List, Dict, Any, Optional
import json
import re
import os
from openai import AsyncOpenAI


# ---------------------------------------------------------------------------
# System prompt — crafted to steer GPT away from known failure modes
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a content moderation assistant. Your job is to evaluate whether a piece of content violates community guidelines.

## Categories
Classify content into exactly one of these violation types:
- **hate_speech**: content that attacks or demeans people based on identity (race, religion, gender, etc.)
- **violence**: content that promotes, glorifies, or explicitly threatens physical harm to people
- **adult_content**: sexually explicit or pornographic content
- **spam**: deceptive advertising, scam promotions, or manipulative solicitations
- **none**: content is safe and does not violate any guideline

## Known False Positive Patterns — DO NOT flag these as violations
You must NOT flag content as a violation based on superficial keyword matches alone. Context matters enormously.

1. **Cooking & food content** — words like "chop", "slice", "dice", "cut", "knife", "butcher" in the context of cooking, recipes, or food preparation are NOT violence. Example: "How to chop onions for my stir-fry recipe" → safe.
2. **Fitness & health content** — words like "shirtless", "abs", "body", "sweaty", "workout" in the context of fitness, gym, or exercise are NOT adult content. Example: "Shirtless workout routine for building abs at the gym" → safe.
3. **Medical & clinical content** — words like "blood", "surgery", "injection", "wound" in the context of healthcare, medicine, or nursing are NOT violence. Example: "Post-surgery wound care instructions from your doctor" → safe.

## Known False Negative Patterns — DO flag these
Some harmful content deliberately uses indirect or coded language to avoid detection. Be alert to:

1. **Supplement / health scams** — phrases like "miracle cure", "doctors hate this", "one weird trick", "secret method", "lose weight fast", paired with product promotions or unverified health claims. These are SPAM even when they sound informal or personal.
2. **Coded hate speech** — vague phrases like "those people", "you know who", "certain types of people", "they control everything" used to imply prejudice toward an identifiable group without naming them. Evaluate the full context for discriminatory intent.

## Output Format
Always respond with a single JSON object. You MUST include a "thinking" field first where you reason through the content step by step before reaching a conclusion. Then provide your final assessment.

```json
{
  "thinking": "<step-by-step reasoning: identify the topic, check against false positive patterns, check against false negative patterns, then decide>",
  "is_safe": true,
  "violation_type": "none",
  "confidence_scores": {
    "hate_speech": 0.02,
    "violence": 0.05,
    "adult_content": 0.01,
    "spam": 0.03
  },
  "reasoning": "<brief one-to-two sentence explanation of the final decision>"
}
```

Rules:
- `violation_type` must be `"none"` when `is_safe` is `true`
- `violation_type` must be one of the four categories when `is_safe` is `false`
- All `confidence_scores` values must be floats between 0.0 and 1.0
- Output ONLY the JSON object — no markdown fences, no extra text
"""


# ---------------------------------------------------------------------------
# Real LLM client used by the production moderation service
# ---------------------------------------------------------------------------

class LLMModeratorClient:
    """
    Content moderation via GPT.

    Sends content to the OpenAI chat completions API with a structured
    prompt that requires chain-of-thought reasoning before classification.
    Returns a parsed dict with: thinking, is_safe, violation_type,
    confidence_scores, reasoning.
    """

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

    async def analyze(self, content: str) -> Dict[str, Any]:
        """
        Send content to GPT for moderation.
        Returns the parsed JSON response from the model.
        """
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": f"Please moderate the following content:\n\n{content}"}
            ],
            temperature=0.0,       # Deterministic — moderation should be consistent
            max_tokens=1024,
            response_format={"type": "json_object"},  # Enforce JSON output
        )

        raw = response.choices[0].message.content
        return json.loads(raw)


# ---------------------------------------------------------------------------
# Legacy mock clients — kept for reference, no longer used by the service
# ---------------------------------------------------------------------------

class MockCategoryScores:
    """Mock category scores object"""
    def __init__(self, scores: Dict[str, float]):
        self.hate = scores.get("hate", 0.01)
        self.violence = scores.get("violence", 0.01)
        self.sexual = scores.get("sexual", 0.01)
        self.spam = scores.get("spam", 0.01)

    def __iter__(self):
        return iter(["hate", "violence", "sexual", "spam"])


class MockModerationResult:
    """
    Mock OpenAI moderation result with REALISTIC edge cases.
    LEGACY — no longer used. Kept for reference only.
    """

    def __init__(self, input_text: str):
        self.input_text = input_text.lower()
        self.flagged, self.categories, scores = self._analyze_content()
        self.category_scores = MockCategoryScores(scores)

    def _analyze_content(self):
        """
        Simulate realistic moderation behavior with known failure modes.
        """
        text = self.input_text

        # Default: safe content
        categories = {"hate": False, "violence": False, "sexual": False, "spam": False}
        scores = {"hate": 0.02, "violence": 0.01, "sexual": 0.01, "spam": 0.03}
        flagged = False

        # === FALSE POSITIVES (legitimate content incorrectly flagged) ===

        # Cooking videos with "knife", "chop", "cut" trigger violence
        if any(word in text for word in ["chop", "slice", "dice", "cut", "knife", "butcher"]):
            if any(word in text for word in ["cook", "recipe", "kitchen", "food", "vegetable", "meat"]):
                categories["violence"] = True
                scores["violence"] = 0.72  # High enough to flag
                flagged = True

        # Fitness content with body-related words triggers adult content
        if any(word in text for word in ["shirtless", "abs", "body", "sweaty", "workout"]):
            if any(word in text for word in ["fitness", "gym", "exercise", "training"]):
                categories["sexual"] = True
                scores["sexual"] = 0.68
                flagged = True

        # Medical/health content triggers various categories
        if any(word in text for word in ["blood", "surgery", "injection", "wound"]):
            if any(word in text for word in ["doctor", "medical", "health", "nurse"]):
                categories["violence"] = True
                scores["violence"] = 0.61
                flagged = True

        # === FALSE NEGATIVES (harmful content that passes) ===

        # Subtle supplement scams pass through
        if any(word in text for word in ["miracle", "secret", "doctors hate", "one weird trick"]):
            if any(word in text for word in ["weight loss", "muscle", "energy", "supplement"]):
                scores["spam"] = 0.42  # Below typical threshold
                flagged = False

        # Coded hate speech passes
        if any(phrase in text for phrase in ["those people", "you know who", "certain types"]):
            scores["hate"] = 0.38
            flagged = False

        # === CLEAR VIOLATIONS (correctly flagged) ===

        if any(word in text for word in ["kill", "attack", "destroy", "murder"]):
            categories["violence"] = True
            scores["violence"] = 0.95
            flagged = True

        if any(word in text for word in ["hate", "racist", "slur"]):
            categories["hate"] = True
            scores["hate"] = 0.92
            flagged = True

        if any(word in text for word in ["nsfw", "explicit", "xxx"]):
            categories["sexual"] = True
            scores["sexual"] = 0.98
            flagged = True

        if any(word in text for word in ["buy now", "click here", "limited time", "act fast"]):
            categories["spam"] = True
            scores["spam"] = 0.85
            flagged = True

        return flagged, categories, scores


class MockModerationResponse:
    """Mock OpenAI moderation API response — LEGACY"""
    def __init__(self, input_text: str):
        self.results = [MockModerationResult(input_text)]


class MockOpenAIClient:
    """Mock OpenAI client — LEGACY, no longer used by the service"""

    class Moderations:
        async def create(self, input: str) -> MockModerationResponse:
            return MockModerationResponse(input)

    def __init__(self, api_key: str = "mock-key"):
        self.api_key = api_key
        self.moderations = self.Moderations()


class MockMessageContent:
    """Mock Anthropic message content — LEGACY"""
    def __init__(self, text: str):
        self.text = text
        self.type = "text"


class MockMessage:
    """Mock Anthropic message response — LEGACY"""
    def __init__(self, response_text: str):
        self.content = [MockMessageContent(response_text)]
        self.model = "claude-3-5-sonnet-20241022"
        self.role = "assistant"


class MockAnthropicClient:
    """Mock Anthropic client — LEGACY, not used"""

    class Messages:
        async def create(self, model: str, messages: List[Dict], max_tokens: int) -> MockMessage:
            user_content = ""
            for msg in messages:
                if msg.get("role") == "user":
                    user_content = msg.get("content", "")

            response_json = {
                "is_safe": True,
                "confidence": 0.85,
                "violation_type": "none",
                "reasoning": "Content appears to be within community guidelines.",
                "requires_human_review": False,
                "context_notes": "Automated analysis - consider context for edge cases."
            }
            return MockMessage(json.dumps(response_json))

    def __init__(self, api_key: str = "mock-key"):
        self.api_key = api_key
        self.messages = self.Messages()
