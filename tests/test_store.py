import pytest
from conftest import csv, load_sample

from analyst.data.store import DataStore
from analyst.errors import DataStoreError, QueryError


def test_schema_summary_lists_tables_and_small_value_sets(store):
    summary = store.schema_summary()
    assert "Table sales (6,899 rows" in summary
    assert "region: VARCHAR, 0.4% null, values: 'Central', 'East', 'North', 'South', 'West'" in (
        summary
    )
    assert "order_date: TIMESTAMP, range 2024-01-01 .. 2025-12-31" in summary


def test_join_across_files(store):
    result = store.query(
        "SELECT c.segment, SUM(s.revenue) AS revenue "
        "FROM sales s JOIN customers c USING (customer_id) GROUP BY 1 ORDER BY 2 DESC"
    )
    assert list(result.df.columns) == ["segment", "revenue"]
    assert set(result.df["segment"]) == {"SMB", "Enterprise", "Consumer"}


def test_results_are_capped_and_flagged_as_truncated(store):
    result = store.query("SELECT * FROM sales")
    assert len(result.df) == 100
    assert result.truncated
    assert not store.query("SELECT * FROM products").truncated


def test_same_file_name_twice_gets_a_new_table_name(store):
    info = store.add_table(load_sample("products"))
    assert info.name == "products_2"


def test_table_limit_is_enforced():
    s = DataStore(max_tables=1)
    s.add_table(csv("a\n1\n"))
    with pytest.raises(DataStoreError, match="at most 1"):
        s.add_table(csv("b\n2\n"))


def test_bad_sql_raises_query_error_with_duckdb_message(store):
    with pytest.raises(QueryError, match="no_such_column"):
        store.query("SELECT no_such_column FROM sales")


def test_drop_table(store):
    store.drop_table("products")
    assert [t.name for t in store.tables] == ["sales", "customers"]
    with pytest.raises(DataStoreError, match="No table named"):
        store.drop_table("products")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_csv('pyproject.toml')",
        "COPY sales TO 'stolen.csv'",
        "SET enable_external_access = true",
        "INSTALL httpfs",
    ],
)
def test_sql_cannot_escape_the_sandbox(store, sql):
    with pytest.raises(QueryError):
        store.query(sql)


def test_slow_queries_are_interrupted_and_the_store_recovers():
    s = DataStore(query_timeout_s=0.3)
    with pytest.raises(QueryError, match="time limit"):
        s.query("SELECT SUM(a.range * b.range) FROM range(200000) a, range(200000) b")
    assert s.query("SELECT 42 AS x").df["x"].iloc[0] == 42
