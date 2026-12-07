from pathlib import Path

from backend.app.logpulse.evaluator import EvaluatorAgent
from backend.app.logpulse.parser import parse_log_text
from backend.app.logpulse.schemas import DatasetSummary


def test_golden_fixture_known_lines_appear_in_top_findings(fixture_root: Path) -> None:
    content = (fixture_root / "injection_corpus.log").read_text()
    lines = parse_log_text(content)
    dataset = DatasetSummary(
        id="ds_fixture",
        source="golden_fixture",
        filename="injection_corpus.log",
        lineCount=len(content.splitlines()),
        expectedAnomalyLines=[17, 18, 19],
    )

    response = EvaluatorAgent().evaluate("eval_fixture", dataset, lines, top_k=5)

    assert response.findings
    assert all(finding.lineStart >= 1 and finding.lineEnd >= finding.lineStart for finding in response.findings)
    covered = {
        line
        for finding in response.findings
        for line in range(finding.lineStart, finding.lineEnd + 1)
    }
    assert {17, 18, 19} & covered


def test_evaluator_ranks_agreement_higher_than_single_weak_signal(fixture_root: Path) -> None:
    content = (fixture_root / "injection_corpus.log").read_text()
    lines = parse_log_text(content)
    dataset = DatasetSummary(id="ds_fixture", source="golden_fixture", filename="fixture.log", lineCount=30)

    response = EvaluatorAgent().evaluate("eval_fixture", dataset, lines, top_k=5)

    top = response.findings[0]
    assert len(top.contributingAgents) >= 2
    assert top.scoreBreakdown["agreementBonus"] > 0
