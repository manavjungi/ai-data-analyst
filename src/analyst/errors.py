"""Application error types.

Errors raised on purpose inherit from AnalystError and carry a message that is safe to show
to the user. Any other exception is treated as a bug: it is logged and reported generically.
"""


class AnalystError(Exception):
    """Base class for expected errors whose message is safe to show to users."""


class CSVValidationError(AnalystError):
    """An uploaded file was rejected (wrong type, empty, unparseable, too big...)."""


class DataStoreError(AnalystError):
    """A table operation failed (limit reached, unknown table...)."""


class QueryError(AnalystError):
    """A SQL query failed. The message is fed back to the LLM so it can fix its query."""
