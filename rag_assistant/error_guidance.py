"""Translate known provider quota errors into actionable user guidance."""


def get_quota_error_guidance(error: Exception) -> tuple[str, str] | None:
    """Return a user-facing title and guidance for known quota failures."""
    error_text = str(error).casefold()

    if any(
        marker in error_text
        for marker in (
            "no credits remaining",
            "insufficient_quota",
            "exceeded your current quota",
        )
    ):
        return (
            "OpenAI API credits are exhausted.",
            "OpenAI rejected the request because the API account has no remaining "
            "credits or quota. Add API credits or adjust the account's billing or "
            "usage limit, then retry. This is separate from your ChatGPT subscription.",
        )

    if "resourceexhausted" in error_text or "free_tier_requests" in error_text:
        return (
            "The Gemini request quota is exhausted; the API key may still be valid.",
            "Google's response reports that the daily free-tier request limit has "
            "been reached. Wait for the retry time shown in Technical details, or "
            "review your Gemini quota and billing in Google AI Studio. You can switch "
            "to OpenAI in Advanced settings only if that provider has a valid key "
            "and available quota.",
        )

    return None
