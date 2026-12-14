"""Typed errors with stable codes surfaced by the API and CLI."""


class AnatomicaError(Exception):
    code = "error"
    http_status = 500

    def __init__(self, message: str, **details):
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "details": self.details}


class InvalidInput(AnatomicaError):
    code = "invalid_input"
    http_status = 422


class NotFound(AnatomicaError):
    code = "not_found"
    http_status = 404


class ResourceLimit(AnatomicaError):
    code = "resource_limit"
    http_status = 413


class QueueFull(AnatomicaError):
    code = "queue_full"
    http_status = 429


class Cancelled(AnatomicaError):
    code = "cancelled"
    http_status = 409


class OutOfMemory(AnatomicaError):
    code = "out_of_memory"
    http_status = 507


class WorkerCrashed(AnatomicaError):
    code = "worker_crashed"
    http_status = 500


def classify_exception(exc: BaseException) -> AnatomicaError:
    """Map arbitrary exceptions to an AnatomicaError with a meaningful message."""
    if isinstance(exc, AnatomicaError):
        return exc
    text = str(exc)
    if isinstance(exc, MemoryError) or "out of memory" in text.lower() or (
        type(exc).__name__ == "OutOfMemoryError"
    ):
        return OutOfMemory(
            "Ran out of memory. Reduce the sequence length, sweep size or patch batch size "
            "in Settings, or unload other models.",
            original=text[:500],
        )
    return AnatomicaError(f"{type(exc).__name__}: {text}"[:2000])
