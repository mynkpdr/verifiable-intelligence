from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from app.allowlist import Allowlist


class SqlValidationError(ValueError):
    """Raised when generated SQL violates the read-only execution contract."""


@dataclass(frozen=True)
class ValidationResult:
    normalized_sql: str
    referenced_tables: list[str] = field(default_factory=list)
    referenced_routines: list[str] = field(default_factory=list)
    has_limit: bool = True


def validate_sql(sql: str, allowlist: Allowlist) -> ValidationResult:
    """Parse and validate one read-only GoogleSQL SELECT statement."""
    try:
        statements = sqlglot.parse(sql, read="bigquery")
    except Exception as exc:
        raise SqlValidationError(f"The SQL could not be parsed: {exc}.") from exc

    if len(statements) != 1:
        raise SqlValidationError(
            f"Expected exactly one SQL statement, got {len(statements)}."
        )

    tree = statements[0]
    if not isinstance(tree, exp.Select):
        raise SqlValidationError(
            f"Only SELECT queries are allowed; got {type(tree).__name__.upper()}."
        )

    _reject_disallowed_nodes(tree)
    cte_names = {cte.alias.lower() for cte in tree.find_all(exp.CTE) if cte.alias}
    referenced_tables = _referenced_tables(tree, cte_names)
    _validate_tables(referenced_tables, allowlist)
    referenced_routines = _referenced_routines(tree)
    _validate_routines(referenced_routines, allowlist)

    has_limit = tree.args.get("limit") is not None
    if not has_limit:
        raise SqlValidationError(
            "Every query must include an explicit LIMIT clause to protect cost and latency."
        )

    return ValidationResult(
        normalized_sql=tree.sql(dialect="bigquery", pretty=True),
        referenced_tables=sorted(referenced_tables),
        referenced_routines=sorted(referenced_routines),
        has_limit=has_limit,
    )


def _reject_disallowed_nodes(tree: exp.Expression) -> None:
    disallowed: tuple[type[exp.Expression], ...] = (
        exp.Alter,
        exp.Command,
        exp.Create,
        exp.Delete,
        exp.Drop,
        exp.Insert,
        exp.Merge,
        exp.Update,
        exp.SetItem,
        exp.Use,
    )
    for node in tree.walk():
        if isinstance(node, disallowed):
            raise SqlValidationError(
                f"Statement type '{node.key.upper()}' is not permitted."
            )


def _referenced_tables(tree: exp.Expression, cte_names: set[str]) -> set[str]:
    tables: set[str] = set()
    for table in tree.find_all(exp.Table):
        parts = [part.name for part in table.parts]
        if len(parts) == 1 and parts[0].lower() in cte_names:
            continue
        if len(parts) != 3:
            raise SqlValidationError(
                f"Table `{table.sql(dialect='bigquery')}` is not fully qualified. "
                "Use `project.dataset.table`."
            )
        tables.add(".".join(parts).lower())
    return tables


def _validate_tables(tables: set[str], allowlist: Allowlist) -> None:
    if not tables:
        raise SqlValidationError("The query must reference at least one approved table.")
    for table in tables:
        if allowlist.blockInformationSchema and ".information_schema." in f".{table}.":
            raise SqlValidationError("INFORMATION_SCHEMA access is blocked.")
        if not allowlist.contains_resource(table):
            approved = ", ".join(resource.quoted_name for resource in allowlist.resources)
            raise SqlValidationError(
                f"Table `{table}` is not approved for this workbench. "
                f"Approved resources: {approved}."
            )


def _referenced_routines(tree: exp.Expression) -> set[str]:
    routines: set[str] = set()
    for function in tree.find_all(exp.Anonymous):
        name = function.name or ""
        if "." in name:
            routines.add(name.strip("`").lower())
    for dot in tree.find_all(exp.Dot):
        if isinstance(dot.expression, exp.Anonymous):
            prefix = dot.this.sql(dialect="bigquery").replace("`", "")
            routines.add(f"{prefix}.{dot.expression.name}".lower())
    return routines


def _validate_routines(routines: set[str], allowlist: Allowlist) -> None:
    for routine in routines:
        if not allowlist.contains_routine(routine):
            approved = ", ".join(routine.full_name for routine in allowlist.routines) or "none"
            raise SqlValidationError(
                f"Routine `{routine}` is not approved. Approved routines: {approved}."
            )
