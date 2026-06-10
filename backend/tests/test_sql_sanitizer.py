"""Unit tests for the forensic SQL safety sanitiser."""

import pytest

from app.agents.forensic_sql_agent import UnsafeSQLError, _sanitize_sql


def test_accepts_plain_select_and_adds_limit():
    out = _sanitize_sql("SELECT * FROM forensic_logs")
    assert out.lower().startswith("select")
    assert "limit" in out.lower()


def test_strips_code_fences():
    out = _sanitize_sql("```sql\nSELECT count(*) FROM cases\n```")
    assert out.lower().startswith("select count(*)")


def test_preserves_existing_limit():
    out = _sanitize_sql("SELECT * FROM forensic_logs LIMIT 10")
    assert out.lower().count("limit") == 1


def test_allows_with_cte():
    out = _sanitize_sql("WITH x AS (SELECT 1) SELECT * FROM x")
    assert out.lower().startswith("with")


@pytest.mark.parametrize(
    "bad",
    [
        "DELETE FROM forensic_logs",
        "DROP TABLE cases",
        "UPDATE cases SET status='closed'",
        "INSERT INTO cases VALUES (1)",
        "SELECT 1; DROP TABLE cases",
        "PRAGMA table_info(cases)",
    ],
)
def test_rejects_dangerous_statements(bad):
    with pytest.raises(UnsafeSQLError):
        _sanitize_sql(bad)
