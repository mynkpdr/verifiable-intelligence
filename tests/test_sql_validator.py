import pytest

from app.allowlist import AllowedResource, Allowlist
from app.sql_validator import SqlValidationError, validate_sql


@pytest.fixture
def allowlist() -> Allowlist:
    return Allowlist(
        version="test",
        resources=[
            AllowedResource(project="demo", dataset="analytics", table="transactions"),
            AllowedResource(project="demo", dataset="analytics", table="customers_view"),
        ],
    )


def test_validates_single_readonly_select(allowlist: Allowlist) -> None:
    result = validate_sql(
        "SELECT Class, COUNT(*) AS transaction_count "
        "FROM `demo.analytics.transactions` "
        "GROUP BY Class "
        "ORDER BY transaction_count DESC "
        "LIMIT 10",
        allowlist,
    )

    assert result.referenced_tables == ["demo.analytics.transactions"]
    assert result.has_limit is True


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM `demo.analytics.transactions` WHERE TRUE",
        "UPDATE `demo.analytics.transactions` SET Amount = 0 WHERE TRUE",
        "DROP TABLE `demo.analytics.transactions`",
        "CREATE TABLE `demo.analytics.copy` AS SELECT * FROM `demo.analytics.transactions`",
        "EXECUTE IMMEDIATE 'SELECT 1'",
        (
            "SELECT * FROM `demo.analytics.transactions`; "
            "SELECT * FROM `demo.analytics.customers_view`"
        ),
    ],
)
def test_rejects_non_readonly_or_multi_statement(sql: str, allowlist: Allowlist) -> None:
    with pytest.raises(SqlValidationError):
        validate_sql(sql, allowlist)


def test_rejects_unauthorized_table(allowlist: Allowlist) -> None:
    with pytest.raises(SqlValidationError, match="not approved"):
        validate_sql("SELECT * FROM `demo.raw.transactions` LIMIT 10", allowlist)


def test_rejects_missing_limit(allowlist: Allowlist) -> None:
    with pytest.raises(SqlValidationError, match="LIMIT"):
        validate_sql("SELECT * FROM `demo.analytics.transactions`", allowlist)


def test_rejects_information_schema_even_if_resource_exists(allowlist: Allowlist) -> None:
    allowlist = allowlist.model_copy(
        update={
            "resources": [
                *allowlist.resources,
                AllowedResource(project="demo", dataset="INFORMATION_SCHEMA", table="JOBS"),
            ]
        }
    )

    with pytest.raises(SqlValidationError, match="INFORMATION_SCHEMA"):
        validate_sql("SELECT * FROM `demo.INFORMATION_SCHEMA.JOBS` LIMIT 10", allowlist)
