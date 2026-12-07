from __future__ import annotations

from collections.abc import Callable

from backend.app.logpulse.schemas import Finding


class ProviderRateLimit(RuntimeError):
    """Raised when an optional narrative provider returns 429."""


def deterministic_narrative(finding: Finding) -> str:
    agents = ", ".join(finding.contributingAgents)
    return (
        f"{finding.title}. Evidence from {agents} spans lines "
        f"{finding.lineStart}-{finding.lineEnd}. {finding.recommendation}"
    )


def build_narrative(
    finding: Finding,
    provider: Callable[[Finding], str] | None = None,
) -> str:
    if provider is None:
        return deterministic_narrative(finding)
    try:
        text = provider(finding).strip()
    except ProviderRateLimit:
        return deterministic_narrative(finding)
    if not text:
        return deterministic_narrative(finding)
    return text
