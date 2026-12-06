from __future__ import annotations


class CompanyAIError(Exception):
    """Domain error carrying a stable code and HTTP status."""

    def __init__(self, code: str, message: str, status_code: int = 400):
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class NotFound(CompanyAIError):
    def __init__(self, code: str = "not_found", message: str = "Not found") -> None:
        super().__init__(code, message, 404)


class Unauthorized(CompanyAIError):
    def __init__(self, message: str = "Invalid or missing API key") -> None:
        super().__init__("unauthorized", message, 401)


class RateLimited(CompanyAIError):
    def __init__(self, message: str = "Too many requests") -> None:
        super().__init__("rate_limited", message, 429)
