import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from analyst.errors import QueryError

FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = (
    exp.Alter,
    exp.Attach,
    exp.Command,
    exp.Copy,
    exp.Create,
    exp.Delete,
    exp.Detach,
    exp.Drop,
    exp.Insert,
    exp.Install,
    exp.Into,
    exp.Merge,
    exp.Pragma,
    exp.Set,
    exp.Transaction,
    exp.TruncateTable,
    exp.Update,
    exp.Use,
)
FORBIDDEN_FUNCTIONS = {"glob", "sniff_csv", "query", "query_table", "getenv", "current_setting"}
FORBIDDEN_FUNCTION_PREFIXES = ("read_", "parquet_", "duckdb_")


def validate_select(sql: str, known_tables: set[str]) -> str:
    """Return the SQL unchanged if it is a single read-only query over known tables.

    Raises QueryError with a message the LLM can act on otherwise.
    """
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except ParseError as e:
        raise QueryError(f"SQL syntax error: {e}") from e

    if len(statements) != 1:
        raise QueryError("Send exactly one SQL statement per call.")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise QueryError("Only read-only SELECT queries are allowed.")

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise QueryError(f"{node.key.upper()} statements are not allowed; use SELECT only.")

    _check_functions(tree)
    _check_tables(tree, known_tables)
    return sql


def _function_name(func: exp.Func) -> str:
    return (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()


def _check_functions(tree: exp.Expression) -> None:
    for func in tree.find_all(exp.Func):
        name = _function_name(func)
        if name in FORBIDDEN_FUNCTIONS or name.startswith(FORBIDDEN_FUNCTION_PREFIXES):
            raise QueryError(f"Function {name}() is not allowed. Query the loaded tables instead.")


def _check_tables(tree: exp.Expression, known_tables: set[str]) -> None:
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    allowed = {t.lower() for t in known_tables} | cte_names
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise QueryError("Table functions are not allowed. Query the loaded tables instead.")
        if table.name.lower() not in allowed:
            available = ", ".join(sorted(known_tables)) or "none"
            raise QueryError(f"Unknown table '{table.name}'. Available tables: {available}.")
