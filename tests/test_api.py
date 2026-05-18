from datetime import UTC, datetime

from fastapi.testclient import TestClient

from app.main import app, get_service
from app.models import (
    AgentExecution,
    ComparisonResult,
    Proof,
    ResultColumn,
    VerificationResponse,
    VerificationTask,
    VisualizationSpec,
)
from app.verification_service import checksum_rows


class FakeService:
    def run(self, request, emit=None):
        response = fake_response(request.question, request.mode)
        if emit:
            emit("stage", {"phase": "schema", "message": "Schema ready", "state": "done"})
            emit("agent", {"id": "sql_agent", "name": "SQL Analyst", "status": "running"})
            emit("execution", {"agent": response.agents[0].model_dump(mode="json", by_alias=True)})
            emit("comparison", response.comparison.model_dump())
            emit("result", response.model_dump(mode="json", by_alias=True))
        return response


def fake_response(question: str, mode: str) -> VerificationResponse:
    rows = [{"category": "Jeans", "total_revenue": 100.0, "items_sold": 4}]
    proof = Proof(
        bigQueryJobId="job",
        jobConsoleUrl="https://console.cloud.google.com/bigquery",
        dryRunBytes="1",
        totalBytesProcessed="1",
        totalBytesBilled="1",
        cacheHit=False,
        rowCount=1,
        resultChecksum=checksum_rows(rows),
        createdAt=datetime.now(UTC),
        location="US",
    )
    agent = AgentExecution(
        id="sql_agent",
        name="SQL Analyst",
        tool="test",
        approach="direct",
        status="accepted",
        rows=rows,
        schema=[
            ResultColumn(name="category", type="STRING"),
            ResultColumn(name="total_revenue", type="FLOAT64"),
            ResultColumn(name="items_sold", type="INT64"),
        ],
        proof=proof,
        rowCount=1,
        checksum=checksum_rows(rows),
    )
    return VerificationResponse(
        runId="run",
        question=question,
        model="gpt-4.1",
        mode=mode,
        task=VerificationTask(
            objective="Verify top retail spend categories.",
            filters=["status = 'Complete'"],
            ranking="total_revenue DESC",
            expectedOutput="Top revenue category",
        ),
        agents=[agent],
        comparison=ComparisonResult(
            verdict="all_agree",
            agreements=["sql_agent"],
            disagreements=[],
            correction="All executable agents agreed.",
            finalAgentId="sql_agent",
        ),
        answer="**Verified.**",
        manualVerification=["Filter status = 'Complete'.", "Sort total_revenue descending."],
        rows=rows,
        schema=[
            ResultColumn(name="category", type="STRING"),
            ResultColumn(name="total_revenue", type="FLOAT64"),
            ResultColumn(name="items_sold", type="INT64"),
        ],
        visualizations=[
            VisualizationSpec(
                type="lollipop",
                title="Revenue",
                x="category",
                y="total_revenue",
                sort="y_desc",
                reason="Shows the verified category revenue.",
            )
        ],
        proof=proof,
    )


def test_verify_endpoint_works_without_live_codex() -> None:
    app.dependency_overrides[get_service] = lambda: FakeService()
    try:
        client = TestClient(app)
        response = client.post(
            "/api/verify",
            json={"question": "Top revenue", "mode": "controlled", "model": "gpt-4.1"},
        )
        assert response.status_code == 200
        assert response.json()["comparison"]["verdict"] == "all_agree"
    finally:
        app.dependency_overrides.clear()


def test_verify_stream_emits_expected_events() -> None:
    app.dependency_overrides[get_service] = lambda: FakeService()
    try:
        client = TestClient(app)
        with client.stream(
            "POST",
            "/api/verify/stream",
            json={"question": "Top revenue", "mode": "controlled", "model": "gpt-4.1"},
        ) as response:
            text = response.read().decode()
        assert "event: stage" in text
        assert "event: agent" in text
        assert "event: execution" in text
        assert "event: comparison" in text
        assert "event: result" in text
    finally:
        app.dependency_overrides.clear()
