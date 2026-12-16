import pandas as pd

ID_UNIQUENESS = 0.95


def is_text(series: pd.Series) -> bool:
    return series.dtype == object or pd.api.types.is_string_dtype(series)


def is_measure(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def is_id_name(name: str) -> bool:
    lowered = name.lower()
    return lowered == "id" or lowered.endswith("_id")


def find_id_column(df: pd.DataFrame, min_uniqueness: float = ID_UNIQUENESS) -> str | None:
    """The ID-like column with the most unique values, if it is unique enough."""
    best, best_ratio = None, min_uniqueness
    for column in df.columns:
        if not is_id_name(str(column)):
            continue
        ratio = df[column].nunique() / max(len(df), 1)
        if ratio >= best_ratio:
            best, best_ratio = column, ratio
    return best


def measure_columns(df: pd.DataFrame) -> list[str]:
    """Numeric columns that hold measurements rather than identifiers or flags."""
    return [
        c
        for c in df.columns
        if is_measure(df[c]) and not is_id_name(str(c)) and df[c].nunique() > 2
    ]


def first_date_column(df: pd.DataFrame) -> str | None:
    return next((c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None)
