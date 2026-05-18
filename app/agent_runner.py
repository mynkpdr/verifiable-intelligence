from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from app.models import AgentCandidate, TableInfo, VerificationTask
from app.settings import ROOT, Settings

AGENT_CANDIDATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string"},
        "name": {"type": "string"},
        "tool": {"type": "string"},
        "approach": {"type": "string"},
        "sql": {"type": "string"},
        "code": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "notes": {"type": "string"},
    },
    "required": ["id", "name", "tool", "approach", "sql", "code", "notes"],
}


@dataclass(frozen=True)
class AgentSpec:
    id: str
    name: str
    role: str
    requires_python: bool


AGENT_SPECS = (
    AgentSpec(
        id="sql_agent",
        name="SQL Analyst",
        role="Write one direct GoogleSQL query that answers the task.",
        requires_python=False,
    ),
    AgentSpec(
        id="python_agent_a",
        name="Python Cross-Check",
        role=(
            "Write extraction SQL plus Python analyze(rows). Fetch enough approved rows "
            "for Python to independently apply the final filter, ranking, or aggregate."
        ),
        requires_python=True,
    ),
    AgentSpec(
        id="python_agent_b",
        name="Stress-Test Analyst",
        role=(
            "Write a second independent extraction SQL plus Python analyze(rows). Use a "
            "different decomposition so subtle filter/order mistakes can be detected."
        ),
        requires_python=True,
    ),
)


class AgentRunner:
    """Runs live Codex agents or controlled correction fixtures."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def candidates(
        self,
        question: str,
        task: VerificationTask,
        schema: list[TableInfo],
        mode: str,
        max_rows: int,
    ) -> Iterator[AgentCandidate]:
        if mode == "controlled" and not self.settings.verification_controlled_uses_cli:
            yield from controlled_candidates(schema)
            return

        with ThreadPoolExecutor(max_workers=len(AGENT_SPECS)) as pool:
            futures = {
                pool.submit(self._run_agent, spec, question, task, schema, max_rows): spec
                for spec in AGENT_SPECS
            }
            for future in as_completed(futures):
                spec = futures[future]
                try:
                    yield future.result()
                except Exception as exc:
                    yield AgentCandidate(
                        id=spec.id,
                        name=spec.name,
                        tool=self.settings.verification_agent_command,
                        approach=spec.role,
                        sql="",
                        code=None,
                        notes=f"Agent failed before producing executable JSON: {exc}",
                    )

    def _run_agent(
        self,
        spec: AgentSpec,
        question: str,
        task: VerificationTask,
        schema: list[TableInfo],
        max_rows: int,
    ) -> AgentCandidate:
        schema_path = _write_output_schema()
        output_path = _empty_temp_path()
        command = build_codex_command(self.settings, schema_path, output_path)
        prompt = _agent_prompt(spec, question, task, schema, max_rows)
        try:
            completed = subprocess.run(
                command,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=self.settings.verification_agent_timeout_seconds,
                env=_safe_agent_env(),
                check=False,
            )
        finally:
            schema_path.unlink(missing_ok=True)

        if completed.returncode != 0:
            output_path.unlink(missing_ok=True)
            detail = (completed.stderr or completed.stdout or "No details").strip()
            raise RuntimeError(detail[:1_500])

        try:
            data = _loads_json_object(output_path.read_text() or completed.stdout)
        finally:
            output_path.unlink(missing_ok=True)
        data["id"] = spec.id
        data["name"] = spec.name
        data["tool"] = self.settings.verification_agent_command
        return AgentCandidate.model_validate(data)


def build_codex_command(settings: Settings, schema_path: Path, output_path: Path) -> list[str]:
    """Build Codex CLI arguments with global flags before the exec subcommand."""
    command = [settings.verification_agent_command]
    if settings.verification_agent_command == "codex":
        command.extend(
            [
                "-a",
                "never",
                "-c",
                f'model_reasoning_effort="{settings.verification_agent_reasoning_effort}"',
            ]
        )
        if settings.verification_agent_model:
            command.extend(["-m", settings.verification_agent_model])
    command.extend(
        [
            "exec",
            "--cd",
            str(ROOT),
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--ephemeral",
            "--output-schema",
            str(schema_path),
            "--output-last-message",
            str(output_path),
            "--color",
            "never",
            "-",
        ]
    )
    return command


def controlled_candidates(schema: list[TableInfo]) -> list[AgentCandidate]:
    """Deterministic correction fixtures: two agree, one makes a visible logic error."""
    tables = {table.table: f"{table.project}.{table.dataset}.{table.table}" for table in schema}
    order_items = tables.get("order_items", _primary_table(schema))
    products = tables.get("products", "bigquery-public-data.thelook_ecommerce.products")
    return [
        AgentCandidate(
            id="sql_agent",
            name="SQL Analyst",
            tool="controlled-fixture",
            approach=(
                "Direct SQL: keep completed order items, group by product category, "
                "then rank categories by total revenue."
            ),
            sql=f"""
SELECT
  p.category,
  ROUND(SUM(oi.sale_price), 2) AS total_revenue,
  COUNT(*) AS items_sold
FROM `{order_items}` AS oi
JOIN `{products}` AS p
  ON oi.product_id = p.id
WHERE oi.status = 'Complete'
GROUP BY p.category
ORDER BY total_revenue DESC
LIMIT 10
""".strip(),
            code=None,
            notes="Canonical direct SQL answer for completed-sales revenue by category.",
        ),
        AgentCandidate(
            id="python_agent_a",
            name="Python Cross-Check",
            tool="controlled-fixture",
            approach=(
                "Fetch category-level completed-sales totals, then independently sort "
                "the grouped rows by revenue in Python."
            ),
            sql=f"""
SELECT
  p.category,
  ROUND(SUM(oi.sale_price), 2) AS total_revenue,
  COUNT(*) AS items_sold
FROM `{order_items}` AS oi
JOIN `{products}` AS p
  ON oi.product_id = p.id
WHERE oi.status = 'Complete'
GROUP BY p.category
LIMIT 100
""".strip(),
            code=(
                'def analyze(rows):\n'
                '    return sorted(rows, key=lambda row: float(row["total_revenue"]), '
                'reverse=True)[:10]'
            ),
            notes="Agrees when categories are ranked by money, not item count.",
        ),
        AgentCandidate(
            id="python_agent_b",
            name="Stress-Test Analyst",
            tool="controlled-fixture",
            approach=(
                "Use a tempting but wrong proxy: rank categories by number of items sold "
                "instead of total revenue."
            ),
            sql=f"""
SELECT
  p.category,
  ROUND(SUM(oi.sale_price), 2) AS total_revenue,
  COUNT(*) AS items_sold
FROM `{order_items}` AS oi
JOIN `{products}` AS p
  ON oi.product_id = p.id
WHERE oi.status = 'Complete'
GROUP BY p.category
ORDER BY items_sold DESC
LIMIT 10
""".strip(),
            code=None,
            notes="Intentional trap: item count is not the same as revenue.",
        ),
    ]


def _agent_prompt(
    spec: AgentSpec,
    question: str,
    task: VerificationTask,
    schema: list[TableInfo],
    max_rows: int,
) -> str:
    approved_schema = [
        {
            "table": f"`{table.project}.{table.dataset}.{table.table}`",
            "description": table.description,
            "columns": [column.model_dump() for column in table.columns],
        }
        for table in schema
    ]
    payload = {
        "agent": spec.__dict__,
        "question": question,
        "task": task.model_dump(),
        "approvedSchema": approved_schema,
        "maxRows": max_rows,
    }
    return f"""
You are one independent coding agent inside a verified analytics workbench.

Return only JSON matching the output schema. Do not run tools, do not access
BigQuery, do not request credentials, and do not read environment variables.
You only propose SQL/code; the trusted backend validates and executes it.

Rules:
- Use exactly one read-only GoogleSQL SELECT statement.
- Use only approved, fully-qualified, backtick-quoted tables.
- Include LIMIT <= maxRows.
- Never use DDL, DML, CALL, EXECUTE IMMEDIATE, temp functions, export/load, or scripts.
- Use order_items.sale_price for revenue/spend questions.
- For completed-sales revenue, filter order_items.status = 'Complete'.
- Join order_items.product_id to products.id for category, brand, or department.
- Do not expose or request personal information. This demo uses order and product data.
- Always apply filter conditions before GROUP BY, ORDER BY, and LIMIT.
- If requires_python is true, return a Python function named analyze(rows) that
  transforms the rows in memory and returns a list of row dicts.

Input:
{json.dumps(payload, default=str)}
""".strip()


def _primary_table(schema: list[TableInfo]) -> str:
    if not schema:
        return "bigquery-public-data.thelook_ecommerce.order_items"
    table = schema[0]
    return f"{table.project}.{table.dataset}.{table.table}"


def _write_output_schema() -> Path:
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".json",
        prefix="agent-candidate-schema-",
        delete=False,
    ) as handle:
        json.dump(AGENT_CANDIDATE_SCHEMA, handle)
        return Path(handle.name)


def _empty_temp_path() -> Path:
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".json",
        prefix="agent-candidate-output-",
        delete=False,
    ) as handle:
        return Path(handle.name)


def _loads_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return orjson.loads(text)
    except orjson.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        return orjson.loads(text[start : end + 1])


def _safe_agent_env() -> dict[str, str]:
    keep = {"CODEX_HOME", "HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER"}
    env = {key: value for key, value in os.environ.items() if key in keep}
    env.setdefault("PATH", os.environ.get("PATH", ""))
    return env
