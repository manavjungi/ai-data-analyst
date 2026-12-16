"""Application error types.

Errors raised on purpose inherit from AnalystError and carry a message that is safe to show
to the user. Any other exception is treated as a bug: it is logged and reported generically.
"""


class AnalystError(Exception):
    """Base class for expected errors whose message is safe to show to users."""


class CSVValidationError(AnalystError):
    """An uploaded file was rejected."""


class NotFoundError(AnalystError):
    """A requested resource (session, table) does not exist."""


class DataStoreError(AnalystError):
    """A table operation failed."""


class TableNotFoundError(DataStoreError, NotFoundError):
    """A table name did not match any loaded table."""


class SessionBusyError(AnalystError):
    """The session is already handling another request."""


class QueryError(AnalystError):
    """A SQL query was rejected or failed."""


class ChartError(AnalystError):
    """A chart could not be built from the requested data."""


class AnalysisError(AnalystError):
    """An analysis (anomaly detection, quality checks) could not run on the given data."""


class LLMError(AnalystError):
    """The LLM provider could not produce a response."""
