"""The exceptions of gligabao_sargo. The status is the HTTP status the same error has in the sargo server."""

from __future__ import annotations


class SargoError(Exception):
    """Base class of every error raised by gligabao_sargo."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class BadRequest(SargoError, ValueError):
    """The arguments are wrong (a bad graph, an option out of range, a label count that does not match, ...)."""


class ModelNotFound(SargoError):
    """The user has no trained model."""


class TrainingConflict(SargoError):
    """The user is already training (on start), or is not training (on cancel)."""


class NotConfigured(SargoError):
    """There is no models directory (`models_dir`) or no global model (`weights`) for what was asked."""


class TrainingFailed(SargoError):
    """A training that was waited for failed; the message is its error."""
