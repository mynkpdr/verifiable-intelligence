from datetime import UTC, datetime

from app.models import (
    AgentCandidate,
    AgentExecution,
    ComparisonResult,
    Proof,
    ResultColumn,
    TableInfo,
    VerificationRequest,
    VerificationTask,
    VisualizationSpec,
)
from app.settings import Settings
from app.verification_service import (
    VerificationService,
    checksum_rows,
    compare_agent_executions,
    comparison_signature,
    fallback_judge,
    safe_visualizations,
)


def proof(rows: list[dict]) -> Proof:
    return Proof(
        bigQueryJobId="job",
        jobConsoleUrl="https://console.cloud.google.com/bigquery",
        dryRunBytes="1",
        totalBytesProcessed="1",
        totalBytesBilled="1",
        cacheHit=False,
        rowCount=len(rows),
        resultChecksum=checksum_rows(rows),
        createdAt=datetime.now(UTC),
        location="US",
    )


def agent(agent_id: str, rows: list[dict]) -> AgentExecution:
    return AgentExecution(
        id=agent_id,
        name=agent_id,
        tool="test",
        approach="test",
        status="accepted",
        sql="SELECT 1",
        rows=rows,
        schema=[ResultColumn(name="total_revenue", type="FLOAT64")],
        proof=proof(rows),
        rowCount=len(rows),
        checksum=checksum_rows(rows),
    )


class ControlledServiceWithoutPlanner(VerificationService):
    @property
    def planner(self):
        raise AssertionError("Controlled mode must not use the LLM planner or judge.")

    def _schema_tables(self) -> list[TableInfo]:
        return [
            TableInfo(
                project="bigquery-public-data",
                dataset="thelook_ecommerce",
                table="order_items",
            ),
            TableInfo(
                project="bigquery-public-data",
                dataset="thelook_ecommerce",
                table="products",
            ),
        ]

    def _execute_candidate(
        self,
        candidate: AgentCandidate,
        run_id: str,
        max_rows: int,
        max_bytes: int,
    ) -> AgentExecution:
        rows = (
            [{"category": "Accessories", "total_revenue": 50, "items_sold": 20}]
            if candidate.id == "python_agent_b"
            else [{"category": "Jeans", "total_revenue": 100, "items_sold": 10}]
        )
        result_schema = [
            ResultColumn(name="category", type="STRING"),
            ResultColumn(name="total_revenue", type="FLOAT64"),
            ResultColumn(name="items_sold", type="INT64"),
        ]
        return AgentExecution(
            id=candidate.id,
            name=candidate.name,
            tool=candidate.tool,
            approach=candidate.approach,
            status="accepted",
            sql=candidate.sql,
            code=candidate.code,
            rows=rows,
            schema=result_schema,
            proof=proof(rows),
            rowCount=len(rows),
            checksum=checksum_rows(rows),
            comparisonSignature=comparison_signature(rows),
        )


def test_comparator_accepts_equivalent_retail_rows_with_rank_column() -> None:
    sql_rows = [{"category": "Jeans", "total_revenue": 100, "items_sold": 10}]
    python_rows = [{"rank": 1, "category": "Jeans", "revenue": "100.0", "item_count": 10}]
    outlier = [{"category": "Accessories", "total_revenue": 50, "items_sold": 20}]

    result = compare_agent_executions(
        [
            agent("sql_agent", sql_rows),
            agent("python_agent_a", python_rows),
            agent("python_agent_b", outlier),
        ]
    )

    assert isinstance(result, ComparisonResult)
    assert result.verdict == "two_of_three_agree"
    assert result.agreements == ["sql_agent", "python_agent_a"]
    assert result.disagreements == ["python_agent_b"]


def test_comparator_accepts_cosmetic_extra_count_column() -> None:
    sql_rows = [
        {"category": "Jeans", "total_revenue": 100},
        {"category": "Coats", "total_revenue": 90},
    ]
    python_rows = [
        {"category": "Jeans", "total_revenue": 100, "items_sold": 10},
        {"category": "Coats", "total_revenue": 90, "items_sold": 3},
    ]
    alternate_rows = [
        {"category": "Jeans", "revenue": "100.0", "item_count": 10},
        {"category": "Coats", "revenue": "90.0", "item_count": 3},
    ]

    result = compare_agent_executions(
        [
            agent("sql_agent", sql_rows),
            agent("python_agent_a", python_rows),
            agent("python_agent_b", alternate_rows),
        ]
    )

    assert result.verdict == "all_agree"
    assert result.agreements == ["sql_agent", "python_agent_a", "python_agent_b"]
    assert result.disagreements == []


def test_comparator_accepts_cosmetic_extra_count_column_for_brands() -> None:
    sql_rows = [
        {"brand": "A", "revenue": 50},
        {"brand": "B", "revenue": 40},
    ]
    python_rows = [
        {"brand": "A", "total_revenue": "50.0", "items_sold": 5},
        {"brand": "B", "total_revenue": "40.0", "items_sold": 4},
    ]
    alternate_rows = [
        {"brand": "A", "completed_revenue": 50, "item_count": 5},
        {"brand": "B", "completed_revenue": 40, "item_count": 4},
    ]

    result = compare_agent_executions(
        [
            agent("sql_agent", sql_rows),
            agent("python_agent_a", python_rows),
            agent("python_agent_b", alternate_rows),
        ]
    )

    assert result.verdict == "all_agree"


def test_comparator_still_rejects_real_row_order_difference() -> None:
    correct = [
        {"category": "Jeans", "total_revenue": 100},
        {"category": "Coats", "total_revenue": 90},
    ]
    wrong_order = [
        {"category": "Coats", "total_revenue": 90, "items_sold": 3},
        {"category": "Jeans", "total_revenue": 100, "items_sold": 10},
    ]

    result = compare_agent_executions(
        [
            agent("sql_agent", correct),
            agent("python_agent_a", [{**row, "items_sold": 1} for row in correct]),
            agent("python_agent_b", wrong_order),
        ]
    )

    assert result.verdict == "two_of_three_agree"
    assert result.agreements == ["sql_agent", "python_agent_a"]
    assert result.disagreements == ["python_agent_b"]


def test_comparator_requires_count_when_task_asks_for_count() -> None:
    task = VerificationTask(
        objective="Compare completed-sales revenue and item count by department.",
        filters=["status = 'Complete'"],
        ranking="total_revenue DESC",
        expectedOutput="Revenue and item count by department.",
    )
    sql_rows = [
        {"department": "Women", "total_revenue": 100},
        {"department": "Men", "total_revenue": 90},
    ]
    python_rows = [
        {"department": "Women", "total_revenue": 100, "items_sold": 10},
        {"department": "Men", "total_revenue": 90, "items_sold": 3},
    ]

    result = compare_agent_executions(
        [
            agent("sql_agent", sql_rows),
            agent("python_agent_a", python_rows),
            agent("python_agent_b", python_rows),
        ],
        task,
    )

    assert result.verdict == "two_of_three_agree"
    assert result.agreements == ["python_agent_a", "python_agent_b"]
    assert result.disagreements == ["sql_agent"]


def test_controlled_mode_uses_deterministic_planning_and_judging() -> None:
    service = ControlledServiceWithoutPlanner(
        Settings(openai_api_key=None, google_application_credentials=None)
    )

    response = service.run(
        VerificationRequest(
            question="Which product categories generated the most completed-sales revenue?",
            mode="controlled",
            model="gpt-4.1",
        )
    )

    assert response.mode == "controlled"
    assert response.comparison.verdict == "two_of_three_agree"
    assert response.proof.plannerRequestId is None
    assert response.proof.judgeRequestId is None
    assert response.answer.startswith("**Verification verdict")


def test_comparator_rejects_wrong_metric_result() -> None:
    correct = [{"category": "Jeans", "total_revenue": 100, "items_sold": 10}]
    wrong = [{"category": "Accessories", "total_revenue": 50, "items_sold": 20}]

    result = compare_agent_executions(
        [
            agent("sql_agent", correct),
            agent("python_agent_a", correct),
            agent("python_agent_b", wrong),
        ]
    )

    assert result.verdict == "two_of_three_agree"
    assert result.disagreements == ["python_agent_b"]
    assert "SUM(sale_price)" in result.correction


def test_comparator_counts_empty_executable_result_as_disagreement() -> None:
    correct = [{"category": "Jeans", "total_revenue": 100, "items_sold": 10}]

    result = compare_agent_executions(
        [
            agent("sql_agent", correct),
            agent("python_agent_a", correct),
            agent("python_agent_b", []),
        ]
    )

    assert result.verdict == "two_of_three_agree"
    assert result.disagreements == ["python_agent_b"]


def test_fallback_judge_returns_response_tuple() -> None:
    rows = [{"category": "Jeans", "total_revenue": 100, "items_sold": 10}]
    comparison = ComparisonResult(
        verdict="all_agree",
        agreements=["sql_agent"],
        disagreements=[],
        correction="All agents agreed.",
        finalAgentId="sql_agent",
    )
    task = VerificationTask(
        objective="Verify top retail spend categories.",
        filters=["status = 'Complete'"],
        ranking="total_revenue DESC",
        expectedOutput="Top revenue categories",
    )

    answer, manual, visualizations, request_id = fallback_judge(
        task,
        [agent("sql_agent", rows)],
        comparison,
        rows,
    )

    assert answer.startswith("**Verification verdict")
    assert manual
    assert visualizations
    assert request_id is None


def test_safe_visualizations_adds_revenue_ladder_for_table_only_rows() -> None:
    rows = [
        {"category": "Jeans", "total_revenue": 100, "items_sold": 10},
        {"category": "Accessories", "total_revenue": 50, "items_sold": 20},
    ]
    visualizations = safe_visualizations(
        [
            VisualizationSpec(
                type="table",
                title="Verified rows",
                reason="The rows are category-level evidence.",
            )
        ],
        ["category", "total_revenue", "items_sold"],
        rows,
    )

    assert visualizations[0].type == "lollipop"
    assert visualizations[1].type == "table"
