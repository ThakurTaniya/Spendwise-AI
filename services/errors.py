"""Exceptions that the Flask layer turns into clean JSON error responses."""


class ServiceError(Exception):
    status_code = 400

    def __init__(self, message: str, status_code: int | None = None, details: dict | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}


class ValidationError(ServiceError):
    status_code = 400


class ModelNotReadyError(ServiceError):
    status_code = 503


class GeminiError(ServiceError):
    status_code = 503


class DocumentError(ServiceError):
    status_code = 400


class ScannedPdfError(DocumentError):
    """PDF has (almost) no extractable text - it needs OCR."""
