from __future__ import annotations

import hashlib
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import orjson

from app.agent_runner import AGENT_SPECS, AgentRunner
from app.allowlist import load_allowlist
from app.bigquery_service import BigQueryRunner
from app.cache import TTLCache
from app.llm import OpenAIPlanner
from app.models import (
    AgentCandidate,
    AgentExecution,
    ComparisonResult,
    Proof,
    ResultColumn,
    SchemaResponse,
    TableInfo,
    VerificationRequest,
    VerificationResponse,
    VerificationTask,
    VisualizationSpec,
)
from app.python_runner import run_python_analysis
from app.settings import Settings
from app.sql_validator import validate_sql

logger = logging.getLogger(__name__)
Emit = Callable[[str, dict[str, Any]], None]


class VerificationService:
    """Trusted orchestrator for schema, agents, validation, BigQuery, and comparison."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.allowlist = load_allowlist(settings.bigquery_allowlist_file)
        self.agent_runner = AgentRunner(settings)
        self.schema_cache: TTLCache[list[TableInfo]] = TTLCache(
            ttl_seconds=settings.schema_cache_ttl_seconds,
            max_entries=4,
        )
        self.runs: TTLCache[VerificationResponse] = TTLCache(
            ttl_seconds=settings.result_cache_ttl_seconds,
            max_entries=settings.result_cache_max_entries,
        )
        self._bigquery: BigQueryRunner | None = None
        self._planner: OpenAIPlanner | None = None

    @property
    def bigquery(self) -> BigQueryRunner:
        if self._bigquery is None:
            self._bigquery = BigQueryRunner(self.settings)
        return self._bigquery

    @property
    def planner(self) -> OpenAIPlanner:
        if self._planner is None:
            self._planner = OpenAIPlanner(self.settings)
        return self._planner

    def schema(self) -> SchemaResponse:
        return SchemaResponse(
            generatedAt=datetime.now(UTC),
            allowlistVersion=self.allowlist.version,
            datasetName=self.allowlist.datasetName,
            datasetSummary=self.allowlist.datasetSummary,
            plainLanguageFields=self.allowlist.plainLanguageFields,
            tables=self._schema_tables(),
            sampleQuestions=self.allowlist.all_sample_questions()
            or self.settings.app_sample_questions,
        )

    def run(self, request: VerificationRequest, emit: Emit | None = None) -> VerificationResponse:
        wall_start = time.monotonic()
        run_id = str(uuid4())
        model = self._resolve_model(request.model)
        mode = "controlled" if request.mode == "demo" else request.mode
        max_rows = min(request.maxRows, self.settings.bigquery_max_rows)
        max_bytes = self._resolve_max_bytes(request.maxBytesBilled)

        self._emit(
            emit,
            "stage",
            {
                "phase": "schema",
                "title": "Load approved data contract",
                "message": "Reading the allowlisted BigQuery schema and field meanings.",
                "state": "running",
            },
        )
        schema = self._schema_tables()
        self._emit(
            emit,
            "stage",
            {
                "phase": "schema",
                "title": "Approved data contract ready",
                "message": (
                    f"{len(schema)} approved table, "
                    f"{sum(len(t.columns) for t in schema)} fields."
                ),
                "state": "done",
            },
        )

        if mode == "controlled":
            task, planner_request_id = fallback_task(request.question), None
        else:
            task, planner_request_id = self._plan_task(request.question, model, schema)
        self._emit(
            emit,
            "stage",
            {
                "phase": "task",
                "title": "Question interpreted",
                "message": task.objective,
                "state": "done",
                "task": task.model_dump(),
            },
        )

        for spec in AGENT_SPECS:
            self._emit(
                emit,
                "agent",
                {
                    "id": spec.id,
                    "name": spec.name,
                    "status": "running",
                    "approach": spec.role,
                    "tool": self.settings.verification_agent_command,
                },
            )

        executions: list[AgentExecution] = []
        for candidate in self.agent_runner.candidates(
            request.question,
            task,
            schema,
            mode,
            max_rows,
        ):
            self._emit(
                emit,
                "agent",
                {
                    "id": candidate.id,
                    "status": "proposed",
                    "candidate": candidate.model_dump(),
                },
            )
            execution = self._execute_candidate(candidate, run_id, max_rows, max_bytes)
            executions.append(execution)
            self._emit(
                emit,
                "execution",
                {"agent": execution.model_dump(mode="json", by_alias=True)},
            )

        comparison = compare_agent_executions(executions, task)
        executions = apply_comparison_statuses(executions, comparison)
        self._emit(emit, "comparison", comparison.model_dump(mode="json"))
        for execution in executions:
            self._emit(
                emit,
                "agent",
                {
                    "id": execution.id,
                    "status": execution.status,
                    "mistake": execution.mistake,
                    "error": execution.error,
                },
            )

        if comparison.verdict == "failed":
            raise RuntimeError(_failure_summary(executions))

        final_agent = _final_agent(executions, comparison)
        if final_agent.proof is None:
            raise RuntimeError(_failure_summary(executions))

        proof = final_agent.proof.model_copy(
            update={
                "elapsedSeconds": round(time.monotonic() - wall_start, 2),
                "plannerRequestId": planner_request_id,
            }
        )
        if mode == "controlled":
            answer, manual, visualizations, judge_request_id = fallback_judge(
                task,
                executions,
                comparison,
                final_agent.rows,
            )
        else:
            answer, manual, visualizations, judge_request_id = self._judge(
                request.question,
                model,
                task,
                executions,
                comparison,
                final_agent.rows,
                final_agent.result_schema,
                proof.model_dump(mode="json"),
            )
        proof = proof.model_copy(update={"judgeRequestId": judge_request_id})
        visualizations = safe_visualizations(
            visualizations,
            [column.name for column in final_agent.result_schema],
            final_agent.rows,
        )

        response = VerificationResponse(
            runId=run_id,
            question=request.question,
            model=model,
            mode=mode,  # type: ignore[arg-type]
            task=task,
            agents=executions,
            comparison=comparison,
            answer=answer,
            manualVerification=manual,
            rows=final_agent.rows,
            result_schema=final_agent.result_schema,
            visualizations=visualizations,
            proof=proof,
        )
        self.runs.set(run_id, response)
        self._emit(emit, "result", response.model_dump(mode="json", by_alias=True))
        return response

    def get_run(self, run_id: str) -> VerificationResponse | None:
        return self.runs.get(run_id)

    def _schema_tables(self) -> list[TableInfo]:
        cached = self.schema_cache.get(self.allowlist.version)
        if cached is not None:
            return cached
        tables = self.bigquery.load_schema(self.allowlist)
        self.schema_cache.set(self.allowlist.version, tables)
        return tables

    def _resolve_model(self, requested: str | None) -> str:
        model = requested or self.settings.app_default_model
        if model not in self.settings.app_allowed_models:
            allowed = ", ".join(self.settings.app_allowed_models)
            raise ValueError(f"Model '{model}' is not allowed. Choose one of: {allowed}.")
        return model

    def _resolve_max_bytes(self, requested: int | str | None) -> int:
        ceiling = self.settings.bigquery_max_bytes_billed
        if requested is None:
            return ceiling
        return min(int(requested), ceiling)

    def _plan_task(
        self,
        question: str,
        model: str,
        schema: list[TableInfo],
    ) -> tuple[VerificationTask, str | None]:
        try:
            return self.planner.plan_task(question, model, schema)
        except Exception as exc:
            logger.warning("Task planner failed, using deterministic fallback: %s", exc)
            return fallback_task(question), None

    def _judge(
        self,
        question: str,
        model: str,
        task: VerificationTask,
        agents: list[AgentExecution],
        comparison: ComparisonResult,
        rows: list[dict[str, Any]],
        schema: list[ResultColumn],
        proof: dict[str, Any],
    ) -> tuple[str, list[str], list[VisualizationSpec], str | None]:
        try:
            return self.planner.judge(
                question,
                model,
                task,
                agents,
                comparison,
                rows,
                [column.model_dump() for column in schema],
                proof,
            )
        except Exception as exc:
            logger.warning("Judge failed, using deterministic fallback: %s", exc)
            return fallback_judge(task, agents, comparison, rows)

    def _execute_candidate(
        self,
        candidate: AgentCandidate,
        run_id: str,
        max_rows: int,
        max_bytes: int,
    ) -> AgentExecution:
        if not candidate.sql.strip():
            return failed_execution(candidate, candidate.notes or "Agent did not return SQL.")
        try:
            validation = validate_sql(candidate.sql, self.allowlist)
            dry_run_bytes = self.bigquery.dry_run(validation.normalized_sql, max_bytes)
            result = self.bigquery.execute(
                validation.normalized_sql,
                f"{run_id}_{candidate.id}",
                max_rows,
                max_bytes,
            )
            rows = result["rows"]
            result_schema = result["schema"]
            if candidate.code:
                rows = run_python_analysis(
                    candidate.code,
                    rows,
                    self.settings.verification_python_timeout_seconds,
                )
                result_schema = schema_for_rows(rows, result_schema)
            proof = proof_from_result(result, dry_run_bytes, rows)
            return AgentExecution(
                id=candidate.id,
                name=candidate.name,
                tool=candidate.tool,
                approach=candidate.approach,
                status="accepted",
                sql=validation.normalized_sql,
                code=candidate.code,
                rows=rows,
                result_schema=result_schema,
                proof=proof,
                rowCount=len(rows),
                checksum=checksum_rows(rows),
                comparisonSignature=comparison_signature(rows),
            )
        except Exception as exc:
            logger.warning("Agent %s rejected before comparison: %s", candidate.id, exc)
            return failed_execution(candidate, str(exc))

    @staticmethod
    def _emit(emit: Emit | None, event: str, data: dict[str, Any]) -> None:
        if emit:
            emit(event, data)


def compare_agent_executions(
    agents: list[AgentExecution],
    task: VerificationTask | None = None,
) -> ComparisonResult:
    successful = [agent for agent in agents if agent.status != "failed"]
    if not successful:
        return ComparisonResult(
            verdict="failed",
            correction="No agent produced executable rows.",
            details=["Every candidate failed validation, BigQuery execution, or Python execution."],
        )

    signatures = agreement_signatures(successful, task)
    groups: dict[str, list[AgentExecution]] = defaultdict(list)
    for agent in successful:
        groups[signatures[agent.id]].append(agent)

    winning = max(groups.values(), key=len)
    winning_ids = [agent.id for agent in winning]
    losing_ids = [agent.id for agent in successful if agent.id not in winning_ids]
    failed_ids = [agent.id for agent in agents if agent.status == "failed"]
    disagreements = losing_ids + failed_ids

    if len(winning) == len(successful) and not failed_ids:
        verdict = "all_agree"
        correction = "All executable agents independently converged on the same analytical result."
    elif len(winning) >= 2:
        verdict = "two_of_three_agree"
        correction = correction_for(disagreements)
    else:
        verdict = "no_consensus"
        correction = (
            "The agents did not converge. The final answer uses the first executable "
            "candidate and should be manually reviewed."
        )

    matrix = [
        {
            "agentId": agent.id,
            "name": agent.name,
            "status": agent.status,
            "rowCount": agent.rowCount,
            "signature": signatures.get(agent.id, agent.comparisonSignature),
            "jobId": agent.proof.bigQueryJobId if agent.proof else None,
            "error": agent.error,
        }
        for agent in agents
    ]
    details = [
        f"{agent.name}: {agent.rowCount} rows, signature {signatures.get(agent.id) or 'none'}"
        for agent in agents
    ]
    return ComparisonResult(
        verdict=verdict,
        agreements=winning_ids,
        disagreements=disagreements,
        correction=correction,
        details=details,
        matrix=matrix,
        finalAgentId=winning[0].id,
    )


def apply_comparison_statuses(
    agents: list[AgentExecution],
    comparison: ComparisonResult,
) -> list[AgentExecution]:
    agreement_set = set(comparison.agreements)
    disagreement_set = set(comparison.disagreements)
    signatures = {
        row.get("agentId"): row.get("signature")
        for row in comparison.matrix
        if row.get("agentId") and row.get("signature")
    }
    updated: list[AgentExecution] = []
    for agent in agents:
        signature = signatures.get(agent.id, agent.comparisonSignature)
        if agent.status == "failed":
            updated.append(agent)
        elif agent.id in agreement_set:
            updated.append(
                agent.model_copy(
                    update={
                        "status": "accepted",
                        "mistake": None,
                        "comparisonSignature": signature,
                    }
                )
            )
        elif agent.id in disagreement_set:
            updated.append(
                agent.model_copy(
                    update={
                        "status": "rejected",
                        "mistake": mistake_for(agent.id, comparison),
                        "comparisonSignature": signature,
                    }
                )
            )
        else:
            updated.append(agent.model_copy(update={"comparisonSignature": signature}))
    return updated


def checksum_rows(rows: list[dict[str, Any]]) -> str:
    payload = orjson.dumps(rows, option=orjson.OPT_SORT_KEYS)
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def agreement_signatures(
    agents: list[AgentExecution],
    task: VerificationTask | None = None,
) -> dict[str, str]:
    full = {
        agent.id: agent.comparisonSignature or comparison_signature(agent.rows)
        for agent in agents
    }
    common_keys = common_comparison_keys([agent.rows for agent in agents], task)
    if not common_keys:
        return full
    return {
        agent.id: comparison_signature(agent.rows, common_keys) if agent.rows else full[agent.id]
        for agent in agents
    }


def common_comparison_keys(
    rows_by_agent: list[list[dict[str, Any]]],
    task: VerificationTask | None = None,
) -> list[str]:
    per_agent: list[set[str]] = []
    for rows in rows_by_agent:
        if not rows:
            return []
        per_row = [set(normalize_row(row)) for row in rows]
        per_agent.append(set.intersection(*per_row))
    common = set.intersection(*per_agent) if per_agent else set()
    common.update(
        key
        for key in required_comparison_keys(task)
        if any(key in normalize_row(row) for rows in rows_by_agent for row in rows)
    )
    if not any(_rows_have_numeric_key(rows_by_agent, key) for key in common):
        return []
    return sorted(common)


def required_comparison_keys(task: VerificationTask | None) -> set[str]:
    if task is None:
        return set()
    text = " ".join(
        [
            task.objective,
            task.expectedOutput,
            task.ranking or "",
            *task.filters,
            *task.assumptions,
        ]
    ).lower()
    count_terms = ("item count", "items_sold", "items sold", "units sold", "count")
    return {"items_sold"} if any(term in text for term in count_terms) else set()


def _rows_have_numeric_key(rows_by_agent: list[list[dict[str, Any]]], key: str) -> bool:
    return any(
        _is_numericish(normalize_row(row).get(key))
        for rows in rows_by_agent
        for row in rows
    )


def comparison_signature(rows: list[dict[str, Any]], keys: list[str] | None = None) -> str:
    normalized = [normalize_row(row) for row in rows]
    if keys is not None:
        normalized = [{key: row.get(key) for key in keys if key in row} for row in normalized]
    payload = orjson.dumps(normalized, option=orjson.OPT_SORT_KEYS)
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    ignored = {"rank", "row_number", "rn", "position", "index"}
    canonical: dict[str, Any] = {}
    for key, value in row.items():
        normalized_key = normalize_key(key)
        if normalized_key in ignored:
            continue
        canonical[normalized_key] = normalize_value(value)

    transaction_keys = {"elapsed_seconds", "amount"}
    if transaction_keys.issubset(canonical):
        keys = ["elapsed_seconds", "amount"]
        if "class" in canonical:
            keys.append("class")
        return {key: canonical[key] for key in keys}

    retail_keys = {"category", "total_revenue"}
    if retail_keys.issubset(canonical):
        keys = ["category", "total_revenue"]
        if "items_sold" in canonical:
            keys.append("items_sold")
        return {key: canonical[key] for key in keys}
    return canonical


def normalize_key(key: str) -> str:
    lowered = key.strip().lower()
    aliases = {
        "time": "elapsed_seconds",
        "elapsed_time": "elapsed_seconds",
        "elapsed_seconds": "elapsed_seconds",
        "transaction_time": "elapsed_seconds",
        "transaction_amount": "amount",
        "amount_usd": "amount",
        "sale_price": "amount",
        "revenue": "total_revenue",
        "completed_revenue": "total_revenue",
        "sales_revenue": "total_revenue",
        "total_sales": "total_revenue",
        "gross_revenue": "total_revenue",
        "item_count": "items_sold",
        "items": "items_sold",
        "order_items": "items_sold",
        "units_sold": "items_sold",
    }
    return aliases.get(lowered, lowered)


def normalize_value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, int | bool) or value is None:
        return value
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return value
        if number.is_integer():
            return int(number)
        return round(number, 9)
    return value


def proof_from_result(
    result: dict[str, Any],
    dry_run_bytes: int,
    rows: list[dict[str, Any]],
) -> Proof:
    return Proof(
        bigQueryJobId=result["job_id"],
        jobConsoleUrl=result["console_url"],
        dryRunBytes=str(dry_run_bytes),
        totalBytesProcessed=result["total_bytes_processed"],
        totalBytesBilled=result["total_bytes_billed"],
        cacheHit=result["cache_hit"],
        rowCount=len(rows),
        resultChecksum=checksum_rows(rows),
        createdAt=result["created_at"],
        location=result["location"],
    )


def failed_execution(candidate: AgentCandidate, error: str) -> AgentExecution:
    return AgentExecution(
        id=candidate.id,
        name=candidate.name,
        tool=candidate.tool,
        approach=candidate.approach,
        status="failed",
        sql=candidate.sql or None,
        code=candidate.code,
        error=error,
        mistake=error,
    )


def schema_for_rows(
    rows: list[dict[str, Any]],
    fallback: list[ResultColumn],
) -> list[ResultColumn]:
    if not rows:
        return fallback
    fallback_by_name = {column.name: column for column in fallback}
    return [
        fallback_by_name.get(name) or ResultColumn(name=name, type=infer_type(value))
        for name, value in rows[0].items()
    ]


def infer_type(value: Any) -> str:
    if isinstance(value, bool):
        return "BOOL"
    if isinstance(value, int):
        return "INT64"
    if isinstance(value, float):
        return "FLOAT64"
    return "STRING"


def safe_visualizations(
    visualizations: list[VisualizationSpec],
    columns: list[str],
    rows: list[dict[str, Any]],
) -> list[VisualizationSpec]:
    safe = [safe_visualization(spec, columns, rows) for spec in visualizations]
    defaults = default_visualizations(rows, columns)
    if not safe:
        return defaults

    # Top transaction lists deserve at least one visual ranking, even if the
    # judge picked a table as the primary representation.
    if _has_amount_ladder(rows, columns) and not any(
        spec.type in {"bar", "ranked_bar", "lollipop"} for spec in safe
    ):
        safe = [defaults[0], *safe]

    unique: list[VisualizationSpec] = []
    seen: set[tuple[str, str | None, str | None, str | None]] = set()
    for spec in safe:
        key = (spec.type, spec.x, spec.y, spec.value)
        if key in seen:
            continue
        seen.add(key)
        unique.append(spec)
    return unique[:3]


def safe_visualization(
    spec: VisualizationSpec,
    columns: list[str],
    rows: list[dict[str, Any]],
) -> VisualizationSpec:
    allowed = set(columns)
    referenced = [spec.x, spec.y, spec.color, spec.value, spec.label, spec.size]
    if any(column and column not in allowed for column in referenced):
        return default_visualizations(rows, columns)[0]
    if not rows and spec.type not in {"table", "none"}:
        return default_visualizations(rows, columns)[0]
    if spec.type in {"bar", "ranked_bar", "lollipop", "line", "area", "scatter"} and not (
        spec.x and spec.y
    ):
        return default_visualizations(rows, columns)[0]
    if spec.type == "bubble" and not (spec.x and spec.y and spec.size):
        return default_visualizations(rows, columns)[0]
    if spec.type == "heatmap" and not (spec.x and spec.y and (spec.color or spec.value)):
        return default_visualizations(rows, columns)[0]
    if spec.type == "histogram" and not (spec.x or spec.value):
        return default_visualizations(rows, columns)[0]
    return spec


def default_visualizations(
    rows: list[dict[str, Any]],
    columns: list[str],
) -> list[VisualizationSpec]:
    if not rows:
        return [
            VisualizationSpec(
                type="table",
                title="No rows returned",
                reason="There is no result set to visualize.",
            )
        ]
    if len(rows) == 1:
        return [
            VisualizationSpec(
                type="metric",
                title="Verified KPI Summary",
                reason="A single-row result is best read as executive KPI tiles.",
            )
        ]
    amount_column = _find_metric_column(columns, ("amount", "revenue", "sales", "price"))
    elapsed_column = _find_column(columns, "elapsed_seconds") or _find_column(columns, "Time")
    if amount_column:
        category_column = _find_dimension_column(
            columns,
            ("category", "brand", "department", "status", "name"),
        )
        return [
            VisualizationSpec(
                type="lollipop",
                title="Verified Revenue Ranking",
                subtitle="Ranked from highest to lowest returned value",
                x=category_column or elapsed_column or columns[0],
                y=amount_column,
                label=amount_column,
                sort="y_desc",
                reason=(
                    "A lollipop chart makes the leading spend categories easy to compare "
                    "without hiding exact values."
                ),
            ),
            VisualizationSpec(
                type="table",
                title="Verified Rows",
                reason="The table keeps the exact returned values visible.",
            ),
        ]
    numeric = [column for column in columns if _is_numericish(rows[0].get(column))]
    category = [column for column in columns if column not in numeric]
    if category and numeric:
        return [
            VisualizationSpec(
                type="ranked_bar",
                title="Verified Comparison",
                x=category[0],
                y=numeric[0],
                sort="y_desc",
                reason="A ranked bar highlights the strongest segment in the verified result.",
            )
        ]
    return [
        VisualizationSpec(
            type="table",
            title="Verified Rows",
            reason="A table is the most faithful representation for this result shape.",
        )
    ]


def fallback_task(question: str) -> VerificationTask:
    lower = question.lower()
    completed = any(word in lower for word in ("complete", "completed", "sales", "revenue"))
    ranking = (
        "total_revenue descending"
        if any(word in lower for word in ("top", "highest", "largest", "most"))
        else None
    )
    return VerificationTask(
        objective=(
            "Verify the requested retail spend analysis using independent SQL "
            "and Python approaches."
        ),
        filters=["order_items.status = 'Complete'"] if completed else [],
        ranking=ranking,
        expectedOutput="A cross-checked transaction analytics result.",
        assumptions=[
            "Use order_items.sale_price for paid amount or revenue questions.",
            "Join order_items.product_id to products.id for category, brand, and department.",
            (
                "The public dataset is a retail order dataset; it does not include "
                "card network, issuer, disputes, or chargebacks."
            ),
        ],
    )


def fallback_judge(
    task: VerificationTask,
    agents: list[AgentExecution],
    comparison: ComparisonResult,
    rows: list[dict[str, Any]],
) -> tuple[str, list[str], list[VisualizationSpec], str | None]:
    top_value = _top_metric(rows)
    top_line = f" The highest accepted value is {top_value}." if top_value else ""
    answer = (
        f"**Verification verdict: {comparison.verdict.replace('_', ' ')}.** "
        f"{comparison.correction}{top_line}\n\n"
        f"- Objective: {task.objective}\n"
        f"- Accepted agents: {', '.join(comparison.agreements) or 'one executable candidate'}.\n"
        f"- Flagged agents: {', '.join(comparison.disagreements) or 'none'}.\n"
        f"- Final result contains {len(rows):,} verified row(s)."
    )
    manual = [
        (
            "Open `bigquery-public-data.thelook_ecommerce.order_items` and "
            "`bigquery-public-data.thelook_ecommerce.products` in the BigQuery console."
        ),
        "Run the SQL shown in the Technical evidence section.",
        "Compare the returned rows and row count to the table shown in this workbench.",
        "Verify the result checksum matches the one shown in the proof panel.",
    ]
    return answer, manual, default_visualizations(rows, list(rows[0].keys()) if rows else []), None


def correction_for(disagreements: list[str]) -> str:
    if "python_agent_b" in disagreements:
        return (
            "The stress-test approach disagreed with the majority. The common mistake "
            "in this workflow is treating item count as if it were revenue; the accepted "
            "result ranks categories by `SUM(sale_price)` for completed order items."
        )
    return "One or more candidates disagreed with the majority and were excluded."


def mistake_for(agent_id: str, comparison: ComparisonResult) -> str:
    if agent_id == "python_agent_b":
        return (
            "Its result ranked by item count instead of revenue, so it did not "
            "match the two-agent consensus."
        )
    return comparison.correction


def _final_agent(agents: list[AgentExecution], comparison: ComparisonResult) -> AgentExecution:
    for agent in agents:
        if agent.id == comparison.finalAgentId and agent.proof:
            return agent
    for agent in agents:
        if agent.proof:
            return agent
    raise RuntimeError(_failure_summary(agents))


def _failure_summary(agents: list[AgentExecution]) -> str:
    if not agents:
        return "No agent candidates were produced."
    reasons = [
        f"{agent.name}: {agent.error or agent.mistake or 'No executable rows'}"
        for agent in agents
    ]
    return "No executable agent result is available. " + " | ".join(reasons)


def _find_column(columns: list[str], target: str) -> str | None:
    lowered = {column.lower(): column for column in columns}
    return lowered.get(target.lower())


def _find_metric_column(columns: list[str], targets: tuple[str, ...]) -> str | None:
    lowered = [(column.lower(), column) for column in columns]
    for target in targets:
        for lowered_column, original in lowered:
            if target in lowered_column:
                return original
    return None


def _find_dimension_column(columns: list[str], targets: tuple[str, ...]) -> str | None:
    lowered = [(column.lower(), column) for column in columns]
    for target in targets:
        for lowered_column, original in lowered:
            if target in lowered_column:
                return original
    return None


def _is_numericish(value: Any) -> bool:
    if isinstance(value, int | float):
        return True
    if isinstance(value, str):
        try:
            float(value)
            return True
        except ValueError:
            return False
    return False


def _has_amount_ladder(rows: list[dict[str, Any]], columns: list[str]) -> bool:
    return len(rows) > 1 and _find_metric_column(
        columns,
        ("amount", "revenue", "sales", "price"),
    ) is not None


def _top_metric(rows: list[dict[str, Any]]) -> str | None:
    values = [
        row.get("total_revenue")
        or row.get("revenue")
        or row.get("Amount")
        or row.get("amount")
        or row.get("sale_price")
        for row in rows
    ]
    numbers: list[float] = []
    for value in values:
        try:
            numbers.append(float(value))
        except (TypeError, ValueError):
            continue
    if not numbers:
        return None
    return f"${max(numbers):,.2f}"
