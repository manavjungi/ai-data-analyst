"""Shared pytest fixtures."""

from pathlib import Path

import pytest

from analyst.data.store import DataStore
from analyst.data.validation import ValidatedCSV, validate_csv

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"
MB = 1024 * 1024


def load_sample(name: str) -> ValidatedCSV:
    return validate_csv(f"{name}.csv", (SAMPLES / f"{name}.csv").read_bytes(), 25 * MB)


def csv(text: str, name: str = "test.csv", encoding: str = "utf-8") -> ValidatedCSV:
    """Validate an inline CSV string."""
    return validate_csv(name, text.encode(encoding), MB)


@pytest.fixture
def store():
    """A fresh store with all three sample tables. Closed after each test."""
    s = DataStore(max_tables=5, max_rows=100)
    for name in ("sales", "customers", "products"):
        s.add_table(load_sample(name))
    yield s
    s.close()
