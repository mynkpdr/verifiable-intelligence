from __future__ import annotations

import base64
import logging
from datetime import UTC, date, datetime, time
from decimal import Decimal
from typing import Any

from google.api_core.exceptions import GoogleAPIError
from google.cloud import bigquery
from google.oauth2 import service_account

from app.allowlist import Allowlist
from app.models import ResultColumn, TableColumn, TableInfo
from app.settings import Settings

logger = logging.getLogger(__name__)


class BigQueryConnectionError(RuntimeError):
    pass


class BigQueryQueryError(RuntimeError):
    pass


class BigQueryRunner:
    """Trusted BigQuery executor. Agents never call BigQuery directly."""

    def __init__(self, settings: Settings) -> None:
        credentials = None
        if settings.google_application_credentials:
            try:
                credentials = service_account.Credentials.from_service_account_file(
                    str(settings.google_application_credentials)
                )
            except Exception as exc:
                raise BigQueryConnectionError(
                    f"Could not load service-account credentials: {exc}"
                ) from exc
        try:
            self.client = bigquery.Client(
                project=settings.bigquery_project_id,
                credentials=credentials,
            )
        except Exception as exc:
            raise BigQueryConnectionError(f"Could not create BigQuery client: {exc}") from exc
        self.settings = settings

    def load_schema(self, allowlist: Allowlist) -> list[TableInfo]:
        tables: list[TableInfo] = []
        for resource in allowlist.resources:
            try:
                table = self.client.get_table(resource.full_name)
            except GoogleAPIError as exc:
                raise BigQueryQueryError(
                    f"Could not fetch schema for `{resource.full_name}`: {exc}"
                ) from exc
            tables.append(
                TableInfo(
                    project=resource.project,
                    dataset=resource.dataset,
                    table=resource.table,
                    resourceType=table.table_type or resource.resourceType,
                    description=resource.description or table.description,
                    tags=resource.tags,
                    columns=[
                        TableColumn(
                            name=field.name,
                            type=field.field_type,
                            mode=field.mode,
                            description=resource.columnDescriptions.get(
                                field.name,
                                field.description,
                            ),
                        )
                        for field in table.schema
                    ],
                    sampleRows=self._sample_rows(table, resource.full_name),
                )
            )
        return tables

    def _sample_rows(self, table: bigquery.Table, full_name: str) -> list[dict[str, Any]]:
        try:
            return [_row_to_json(row) for row in self.client.list_rows(table, max_results=3)]
        except GoogleAPIError as exc:
            logger.warning("Could not fetch sample rows for `%s`: %s", full_name, exc)
            return []

    def dry_run(self, sql: str, max_bytes_billed: int) -> int:
        job_config = bigquery.QueryJobConfig(
            dry_run=True,
            use_legacy_sql=False,
            maximum_bytes_billed=max_bytes_billed,
        )
        try:
            job = self.client.query(
                sql,
                job_config=job_config,
                location=self.settings.bigquery_location,
            )
            return int(job.total_bytes_processed or 0)
        except GoogleAPIError as exc:
            raise BigQueryQueryError(f"BigQuery dry run failed: {exc}") from exc

    def execute(
        self,
        sql: str,
        run_id: str,
        max_rows: int,
        max_bytes_billed: int,
    ) -> dict[str, Any]:
        job_config = bigquery.QueryJobConfig(
            use_legacy_sql=False,
            use_query_cache=True,
            maximum_bytes_billed=max_bytes_billed,
            labels={"app": "verification_workbench", "run_id": run_id.replace("-", "_")[:63]},
        )
        job_config.job_timeout_ms = self.settings.bigquery_job_timeout_ms
        try:
            job = self.client.query(
                sql,
                job_config=job_config,
                location=self.settings.bigquery_location,
            )
            rows_iter = job.result(
                timeout=self.settings.query_timeout_seconds,
                max_results=max_rows,
            )
        except GoogleAPIError as exc:
            raise BigQueryQueryError(f"BigQuery query execution failed: {exc}") from exc

        rows = [_row_to_json(row) for row in rows_iter]
        schema = [
            ResultColumn(name=field.name, type=field.field_type, mode=field.mode)
            for field in rows_iter.schema
        ]
        location = job.location or self.settings.bigquery_location
        project = job.project or self.client.project
        logger.info("BigQuery job %s returned %d rows", job.job_id, len(rows))
        return {
            "rows": rows,
            "schema": schema,
            "job_id": job.job_id,
            "project": project,
            "location": location,
            "console_url": _job_url(project, location, job.job_id),
            "total_bytes_processed": str(job.total_bytes_processed or 0),
            "total_bytes_billed": str(job.total_bytes_billed or 0),
            "cache_hit": bool(job.cache_hit),
            "created_at": job.created or datetime.now(UTC),
        }


def _job_url(project: str, location: str, job_id: str) -> str:
    return (
        "https://console.cloud.google.com/bigquery"
        f"?project={project}&j={location}:{project}.{job_id}&page=queryresults"
    )


def _row_to_json(row: bigquery.table.Row) -> dict[str, Any]:
    return {key: _jsonable(value) for key, value in dict(row.items()).items()}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    return value
