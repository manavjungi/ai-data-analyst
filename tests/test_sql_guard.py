import pytest

from analyst.data.sql_guard import validate_select
from analyst.errors import QueryError

TABLES = {"sales", "customers"}


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT region, SUM(revenue) FROM sales GROUP BY 1",
        "SELECT * FROM sales s JOIN customers c USING (customer_id)",
        "WITH m AS (SELECT * FROM sales) SELECT COUNT(*) FROM m",
        "SELECT 1 UNION ALL SELECT 2",
        "SELECT * FROM sales WHERE region IN (SELECT region FROM sales LIMIT 1)",
        "SELECT date_trunc('month', order_date) AS m, SUM(revenue) FROM SALES GROUP BY 1",
    ],
)
def test_allows_read_only_queries(sql):
    assert validate_select(sql, TABLES) == sql


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("DROP TABLE sales", "Only read-only SELECT"),
        ("DELETE FROM sales", "Only read-only SELECT"),
        ("UPDATE sales SET revenue = 0", "Only read-only SELECT"),
        ("CREATE TABLE x AS SELECT 1", "Only read-only SELECT"),
        ("COPY sales TO 'out.csv'", "Only read-only SELECT"),
        ("ATTACH 'other.db'", "Only read-only SELECT"),
        ("PRAGMA version", "Only read-only SELECT"),
        ("SET threads = 1", "Only read-only SELECT"),
        ("WITH x AS (SELECT 1) INSERT INTO sales SELECT * FROM x", "Only read-only SELECT"),
        ("SELECT 1; DROP TABLE sales", "exactly one SQL statement"),
        ("SELECT * FROM read_csv('secrets.csv')", "read_csv"),
        ("SELECT read_text('secrets.txt')", "read_text"),
        ("SELECT * FROM duckdb_settings()", "duckdb_settings"),
        ("SELECT * FROM orders", "Unknown table 'orders'"),
        ("SELEC * FROM sales", "syntax error"),
    ],
)
def test_rejects_unsafe_or_invalid_queries(sql, message):
    with pytest.raises(QueryError, match=message):
        validate_select(sql, TABLES)


def test_unknown_table_message_lists_available_tables():
    with pytest.raises(QueryError, match="Available tables: customers, sales"):
        validate_select("SELECT * FROM order_items", TABLES)
