from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI, OpenAIError

from app.models import (
    AgentExecution,
    ComparisonResult,
    TableInfo,
    VerificationTask,
    VisualizationSpec,
)
from app.settings import Settings

logger = logging.getLogger(__name__)


VISUALIZATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "type": {
            "type": "string",
            "enum": [
                "metric",
                "table",
                "bar",
                "ranked_bar",
                "lollipop",
                "line",
                "area",
                "scatter",
                "bubble",
                "histogram",
                "heatmap",
                "none",
            ],
        },
        "title": {"type": "string"},
        "subtitle": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "x": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "y": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "color": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "value": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "label": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "size": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "sort": {"type": "string", "enum": ["none", "x", "y_asc", "y_desc"]},
        "reason": {"type": "string"},
    },
    "required": [
        "type",
        "title",
        "subtitle",
        "x",
        "y",
        "color",
        "value",
        "label",
        "size",
        "sort",
        "reason",
    ],
}

VERIFICATION_TASK_SCHEMA: dict[str, Any] = {
    "name": "verification_task",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "objective": {"type": "string"},
            "filters": {"type": "array", "items": {"type": "string"}},
            "ranking": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "expectedOutput": {"type": "string"},
            "assumptions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["objective", "filters", "ranking", "expectedOutput", "assumptions"],
    },
}

VERIFICATION_JUDGE_SCHEMA: dict[str, Any] = {
    "name": "verification_judge",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "answer": {"type": "string"},
            "manualVerification": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {"type": "string"},
            },
            "visualizations": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": VISUALIZATION_SCHEMA,
            },
        },
        "required": ["answer", "manualVerification", "visualizations"],
    },
}


class OpenAIPlanner:
    """LLM adapter for task interpretation and final evidence-grounded narrative."""

    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)

    def plan_task(
        self,
        question: str,
        model: str,
        schema: list[TableInfo],
    ) -> tuple[VerificationTask, str | None]:
        try:
            completion = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "developer", "content": _task_prompt()},
                    {"role": "user", "content": _schema_payload(question, schema)},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": VERIFICATION_TASK_SCHEMA,
                },
            )
        except OpenAIError as exc:
            raise RuntimeError(f"The model could not interpret the question: {exc}") from exc

        content = completion.choices[0].message.content or "{}"
        task = VerificationTask.model_validate(json.loads(content))
        return task, getattr(completion, "_request_id", None)

    def judge(
        self,
        question: str,
        model: str,
        task: VerificationTask,
        agents: list[AgentExecution],
        comparison: ComparisonResult,
        rows: list[dict[str, Any]],
        schema: list[dict[str, Any]],
        proof: dict[str, Any],
    ) -> tuple[str, list[str], list[VisualizationSpec], str | None]:
        payload = {
            "question": question,
            "task": task.model_dump(),
            "agents": [agent.model_dump(mode="json", by_alias=True) for agent in agents],
            "comparison": comparison.model_dump(),
            "acceptedRows": rows[:100],
            "schema": schema,
            "proof": proof,
            "totalRows": len(rows),
        }
        try:
            completion = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "developer", "content": _judge_prompt()},
                    {"role": "user", "content": json.dumps(payload, default=str)},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": VERIFICATION_JUDGE_SCHEMA,
                },
            )
        except OpenAIError as exc:
            raise RuntimeError(f"The model could not write the verified answer: {exc}") from exc

        content = completion.choices[0].message.content or "{}"
        parsed = json.loads(content)
        return (
            parsed.get("answer", ""),
            parsed.get("manualVerification", []),
            [VisualizationSpec.model_validate(spec) for spec in parsed.get("visualizations", [])],
            getattr(completion, "_request_id", None),
        )


def _schema_payload(question: str, schema: list[TableInfo]) -> str:
    return json.dumps(
        {
            "question": question,
            "approvedSchema": [
                {
                    "table": f"`{table.project}.{table.dataset}.{table.table}`",
                    "resourceType": table.resourceType,
                    "description": table.description,
                    "columns": [column.model_dump() for column in table.columns],
                }
                for table in schema
            ],
        },
        default=str,
    )


def _task_prompt() -> str:
    return """
You interpret business questions about a retail e-commerce transaction dataset.
Return only the required JSON object.

Dataset columns:
- order_items.sale_price: amount paid for one order item.
- order_items.status: item state such as Complete, Shipped, Cancelled,
  Processing, or Returned. For revenue analysis, prefer status = 'Complete'
  unless the user asks for all statuses.
- order_items.created_at: timestamp when the order item was created.
- order_items.order_id: order identifier; one order can have multiple items.
- order_items.user_id: anonymized customer identifier.
- order_items.product_id joins to products.id.
- products.category: product category.
- products.brand: product brand.
- products.department: product department.
- products.retail_price and products.cost are product catalog values, not the
  actual paid amount. Use sale_price for spend/revenue questions.

Your output is an analysis contract for three independent coding agents. Make
filters, ranking, grain, and expected output explicit. If the user asks for
something not in the dataset (card network, issuer, merchant IDs, payment method,
chargebacks, disputes, or real customer identity), state the limitation clearly
and substitute the closest available retail-spend analysis.
""".strip()


def _judge_prompt() -> str:
    return """
You are the final verifier for a retail spend analytics workbench.
You receive executed evidence: the user question, task contract, agent outputs,
comparison result, accepted rows, result schema, and proof.

Hard rules:
- Use only the provided rows and proof. Never invent values not in the data.
- Write a direct answer in plain English Markdown. Start with a bold one-sentence
  summary, then 2-4 bullet points with concrete numbers from the rows.
- If one agent was rejected, explain in plain terms what logic mistake it made
  and why the accepted result is correct.
- Manual verification steps must be actionable in the BigQuery console by anyone:
  open the table, apply the filters shown, sort or group as described, compare
  the numbers to what is shown here.
- Visualization specs must use exact column names from the returned schema.
  For top-N categories, brands, departments, or statuses use lollipop or
  ranked_bar plus a table.
  For single-row summaries use metric tiles.
  For two-column breakdowns use bar, ranked_bar, or heatmap.
  For monthly trends use line or area.
  Choose table when the data is best read row-by-row.

Return only JSON matching the schema.
""".strip()
