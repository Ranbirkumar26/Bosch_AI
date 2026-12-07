from backend.app.logpulse.llm import ProviderRateLimit, build_narrative
from backend.app.logpulse.schemas import Finding


def _finding() -> Finding:
    return Finding(
        id="finding_1",
        title="Failure sequence detected",
        severity="high",
        confidence=0.8,
        lineStart=17,
        lineEnd=19,
        primaryEvidence=["ev_1"],
        contributingAgents=["openstack_sequence"],
        explanation="Sequence evidence.",
        recommendation="Inspect nova-compute.",
        sourceDataset="test",
    )


def test_optional_llm_429_falls_back_to_deterministic_narrative() -> None:
    def provider(_: Finding) -> str:
        raise ProviderRateLimit("429")

    narrative = build_narrative(_finding(), provider)

    assert "Failure sequence detected" in narrative
    assert "lines 17-19" in narrative


def test_optional_llm_empty_response_falls_back_to_deterministic_narrative() -> None:
    narrative = build_narrative(_finding(), lambda _: "")

    assert "Inspect nova-compute" in narrative
