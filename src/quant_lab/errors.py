"""Error types. Every message starts with a bracketed code, e.g. ``[naive_datetime] ...``."""


class QuantLabError(Exception):
    """Base error: ``str(e) == f"[{code}] {message}"``."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")

    def __reduce__(self):
        return (type(self), (self.code, self.message))


class LookAheadError(QuantLabError):
    """A read would have used information not yet known at the requested date."""

    def __init__(self, message: str) -> None:
        super().__init__("lookahead", message)

    def __reduce__(self):
        return (type(self), (self.message,))
