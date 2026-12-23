"""Error types. Every message starts with a bracketed code, e.g. ``[naive_datetime] ...``."""


class QuantLabError(Exception):
    """Base error: ``str(e) == f"[{code}] {message}"``."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")

    def __reduce__(self):  # the attributes set after construction (``fix``) travel too
        return (type(self), (self.code, self.message), self.__dict__ or None)


class LookAheadError(QuantLabError):
    """A read would have used information not yet known at the requested date.

    The code is ``lookahead`` unless a more precise one is given (e.g. ``unserved_chunk``).
    """

    def __init__(self, message: str, *, code: str = "lookahead") -> None:
        super().__init__(code, message)

    def __reduce__(self):
        return (_lookahead_error, (type(self), self.message, self.code), self.__dict__ or None)


def _lookahead_error(cls: type[LookAheadError], message: str, code: str) -> LookAheadError:
    """Unpickling helper: the code is keyword-only."""
    return cls(message, code=code)


class QuantLabWarning(UserWarning):
    """A recoverable condition reported without stopping the computation.

    Its message starts with a bracketed code like errors do, e.g. ``[graph_degenerate] ...``: a graph
    measure on a graph with fewer than three non-isolated nodes returns NaN and emits this warning.
    """
