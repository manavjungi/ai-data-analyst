"""Validate and clean an uploaded CSV before it reaches the database.

The pipeline, in order (each step either fixes something and records a warning, or rejects
the file with a CSVValidationError whose message tells the user what to do):

  1. File checks     .csv extension, not empty, under the size limit, not a binary file
  2. Decode          bytes -> text, trying UTF-8 then Windows/Latin encodings
  3. Sniff delimiter  , ; tab or |
  4. Parse           pandas.read_csv, strict: malformed rows reject the file
  5. Clean columns   SQL-friendly snake_case names, unique, no reserved words
  6. Drop empties    fully empty columns and rows
  7. Infer types     "$1,200" -> 1200.0, "15/01/2024" -> datetime
  8. Quality notes   duplicate rows, mostly-empty columns

Design choice: be strict about structure (we never silently drop malformed rows, since that
would quietly change the user's answers) but forgiving about formatting (we clean names,
currency symbols and date formats automatically, and say so in warnings).
"""

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import PurePath

import pandas as pd

from analyst.errors import CSVValidationError

DELIMITERS = ",;\t|"
# utf-8-sig handles the invisible byte-order mark Excel adds. cp1252 is Excel's default on
# Windows (handles €, smart quotes). latin-1 maps every byte, so it never fails: last resort.
ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
TYPE_MATCH_THRESHOLD = 0.95  # convert a text column only if >=95% of its values fit the type
SAMPLE_CHARS = 64_000

# Words that break unquoted SQL if used as column names (LLMs often forget to quote them).
SQL_RESERVED = {
    "all",
    "and",
    "as",
    "between",
    "by",
    "case",
    "create",
    "delete",
    "distinct",
    "drop",
    "else",
    "end",
    "from",
    "group",
    "having",
    "in",
    "insert",
    "is",
    "join",
    "like",
    "limit",
    "not",
    "null",
    "on",
    "or",
    "order",
    "select",
    "table",
    "then",
    "union",
    "update",
    "user",
    "when",
    "where",
}
DATE_FORMATS = (
    "ISO8601",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%Y/%m/%d",
    "%d %b %Y",
    "%b %d, %Y",
    "%d/%m/%Y %H:%M",
    "%m/%d/%Y %H:%M",
)
_SWAPPED_DAY_MONTH = {"%d/%m/%Y": "%m/%d/%Y", "%d/%m/%Y %H:%M": "%m/%d/%Y %H:%M"}
_CURRENCY_OR_SPACE = re.compile(r"[\s$€£₹]")
_THOUSANDS = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")  # 1,234,567.89 (not 1,5)


@dataclass
class ValidatedCSV:
    table_name: str
    original_filename: str
    df: pd.DataFrame
    encoding: str
    delimiter: str
    column_renames: dict[str, str] = field(default_factory=dict)  # original -> cleaned
    warnings: list[str] = field(default_factory=list)


def validate_csv(filename: str, raw: bytes, max_bytes: int) -> ValidatedCSV:
    """Run the full pipeline. Raises CSVValidationError if the file can't be accepted."""
    _check_file(filename, raw, max_bytes)
    text, encoding = _decode(raw)
    delimiter = _sniff_delimiter(text)
    df = _parse(text, delimiter, filename)

    warnings: list[str] = []
    if encoding != "utf-8-sig":
        warnings.append(f"File isn't UTF-8; read it as {encoding}. Check accented characters.")
    df, renames = _clean_columns(df)
    if renames:
        shown = ", ".join(f"'{a}' -> '{b}'" for a, b in list(renames.items())[:5])
        more = f" (+{len(renames) - 5} more)" if len(renames) > 5 else ""
        warnings.append(f"Renamed {len(renames)} column(s) for SQL: {shown}{more}")
    df = _drop_empty(df, warnings)
    df = _infer_types(df, warnings)
    _quality_notes(df, warnings)

    return ValidatedCSV(
        table_name=to_identifier(PurePath(filename).stem, fallback="table"),
        original_filename=filename,
        df=df,
        encoding=encoding,
        delimiter=delimiter,
        column_renames=renames,
        warnings=warnings,
    )


def to_identifier(name: str, fallback: str) -> str:
    """'Order Date (UTC)' -> 'order_date_utc'. Safe to use unquoted in SQL."""
    ident = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    if not ident:
        return fallback
    if ident[0].isdigit():
        ident = f"col_{ident}"
    if ident in SQL_RESERVED:
        ident = f"{ident}_col"
    return ident


# --- 1-4: getting from bytes to a DataFrame -------------------------------------------------


def _check_file(filename: str, raw: bytes, max_bytes: int) -> None:
    if PurePath(filename).suffix.lower() != ".csv":
        raise CSVValidationError(f"'{filename}' isn't a .csv file.")
    if not raw.strip():
        raise CSVValidationError(f"'{filename}' is empty.")
    if len(raw) > max_bytes:
        raise CSVValidationError(
            f"'{filename}' is {len(raw) / 1_048_576:.1f} MB; the limit is "
            f"{max_bytes / 1_048_576:.0f} MB."
        )
    # Excel .xlsx files are ZIP archives (start with "PK"); text files never contain NUL bytes.
    if raw.startswith(b"PK\x03\x04") or b"\x00" in raw[:8192]:
        raise CSVValidationError(
            f"'{filename}' looks like a binary file (maybe Excel). Export it as CSV first."
        )


def _decode(raw: bytes) -> tuple[str, str]:
    for encoding in ENCODINGS:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise AssertionError("unreachable: latin-1 decodes any byte sequence")


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:SAMPLE_CHARS], delimiters=DELIMITERS).delimiter
    except csv.Error:
        return ","  # Sniffer gives up on single-column files; comma is the safe default


def _parse(text: str, delimiter: str, filename: str) -> pd.DataFrame:
    # European CSVs separate fields with ';' because ',' is their decimal mark ("1,5" = 1.5).
    decimal = "," if delimiter == ";" else "."
    try:
        df = pd.read_csv(io.StringIO(text), sep=delimiter, decimal=decimal, skipinitialspace=True)
    except pd.errors.EmptyDataError as e:
        raise CSVValidationError(f"'{filename}' has no columns.") from e
    except pd.errors.ParserError as e:
        # pandas says e.g. "Expected 5 fields in line 12, saw 7". Pass that on.
        raise CSVValidationError(f"'{filename}' has malformed rows: {e}".strip()) from e
    if df.empty:
        raise CSVValidationError(f"'{filename}' has a header but no data rows.")
    return df


# --- 5-8: cleaning ----------------------------------------------------------------------------


def _clean_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    seen: set[str] = set()
    new_names, renames = [], {}
    for i, original in enumerate(df.columns):
        original = str(original)
        # pandas names blank headers "Unnamed: 3"; treat them as blank.
        base = "" if original.startswith("Unnamed:") else original
        name = to_identifier(base, fallback=f"column_{i + 1}")
        candidate, n = name, 2
        while candidate in seen:  # duplicates -> amount, amount_2, amount_3
            candidate, n = f"{name}_{n}", n + 1
        seen.add(candidate)
        new_names.append(candidate)
        if candidate != original:
            renames[original] = candidate
    df = df.copy()
    df.columns = new_names
    return df, renames


def _drop_empty(df: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        warnings.append(f"Dropped {len(empty_cols)} empty column(s): {', '.join(empty_cols)}")
    if df.columns.empty:
        raise CSVValidationError("Every column in the file is empty.")
    empty_rows = df.isna().all(axis=1)
    if empty_rows.any():
        df = df[~empty_rows].reset_index(drop=True)
        warnings.append(f"Dropped {int(empty_rows.sum())} empty row(s).")
    return df


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _try_numeric(s: pd.Series) -> pd.Series | None:
    """'$1,200.50' -> 1200.5 when nearly all values look numeric, else None."""
    values = s.dropna().astype(str)
    if values.empty:
        return None
    cleaned = values.str.replace(_CURRENCY_OR_SPACE, "", regex=True)
    cleaned = cleaned.where(~cleaned.str.match(_THOUSANDS), cleaned.str.replace(",", ""))
    parsed = pd.to_numeric(cleaned, errors="coerce")
    if parsed.notna().mean() < TYPE_MATCH_THRESHOLD:
        return None
    return parsed.reindex(s.index)  # missing values stay missing


def _try_datetime(s: pd.Series) -> tuple[pd.Series, str] | None:
    """Try common date formats in order; return the first that fits nearly all values."""
    values = s.dropna().astype(str).str.strip()
    # Cheap pre-filter: dates contain digits and are short. Skips free-text columns quickly.
    if values.empty:
        return None
    looks_like_date = values.str.match(r"^(?=.*\d).{6,30}$").mean()
    if looks_like_date < TYPE_MATCH_THRESHOLD:
        return None
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(values, format=fmt, errors="coerce")
        if parsed.notna().mean() >= TYPE_MATCH_THRESHOLD:
            # 03/04/2024: is that 3 April or March 4? If the swapped format also fits, say so.
            swapped = _SWAPPED_DAY_MONTH.get(fmt)
            if swapped and pd.to_datetime(values, format=swapped, errors="coerce").notna().all():
                fmt += ", ambiguous: assumed day before month"
            return parsed.reindex(s.index), fmt
    return None


def _infer_types(df: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if not _is_text(df[col]):
            continue  # pandas already parsed it as a number/bool
        before_nulls = int(df[col].isna().sum())
        if (numeric := _try_numeric(df[col])) is not None:
            df[col], kind = numeric, "number"
        elif (dated := _try_datetime(df[col])) is not None:
            df[col], fmt = dated
            kind = f"date ({fmt})"
        else:
            continue
        lost = int(df[col].isna().sum()) - before_nulls
        note = f"; {lost} unparseable value(s) set to empty" if lost else ""
        warnings.append(f"Converted '{col}' from text to {kind}{note}.")
    return df


def _quality_notes(df: pd.DataFrame, warnings: list[str]) -> None:
    dupes = int(df.duplicated().sum())
    if dupes:
        warnings.append(f"{dupes} exact duplicate row(s) found (kept; ask me to check them).")
    for col in df.columns:
        null_pct = df[col].isna().mean()
        if null_pct > 0.2:
            warnings.append(f"Column '{col}' is {null_pct:.0%} empty.")
