"""FastAPI middleware enforcing pre-execution injection checks and PII redaction."""

from __future__ import annotations

import json

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from llmops.guardrails.injection import InputGuardrail


class GuardrailViolationError(ValueError):
    """Raised when input fails security guardrail checks."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        super().__init__(f"Input rejected by security guardrails: {', '.join(reasons)}")


class GuardrailMiddleware(BaseHTTPMiddleware):
    """Inspect JSON ``prompt``/``query``/``input`` fields before route handlers run.

    Rejects prompt or SQL injection payloads with HTTP 400 and masks PII in the
    forwarded request body so downstream handlers never observe raw PII.
    """

    def __init__(
        self,
        app: ASGIApp,
        guardrail: InputGuardrail | None = None,
        inspected_fields: tuple[str, ...] = ("prompt", "query", "input"),
    ) -> None:
        super().__init__(app)
        self._guardrail = guardrail or InputGuardrail()
        self._inspected_fields = inspected_fields

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Inspect POST/PUT/PATCH JSON payloads before passing to downstream handlers."""
        if request.method not in {"POST", "PUT", "PATCH"}:
            return await call_next(request)

        content_type = request.headers.get("content-type", "")
        if "application/json" not in content_type.lower():
            return await call_next(request)

        raw_body = await request.body()
        if not raw_body:
            return await call_next(request)

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return await call_next(request)

        if not isinstance(payload, dict):
            return await call_next(request)

        modified = False
        all_redactions: dict[str, int] = {}
        for field in self._inspected_fields:
            value = payload.get(field)
            if isinstance(value, str):
                result = self._guardrail.inspect(value)
                if not result.allowed:
                    return JSONResponse(
                        status_code=400,
                        content={
                            "error": "guardrail_violation",
                            "reasons": result.rejection_reasons,
                        },
                    )
                if result.sanitized_text != value:
                    payload[field] = result.sanitized_text
                    modified = True
                for pii_type, count in result.redactions.items():
                    all_redactions[pii_type] = all_redactions.get(pii_type, 0) + count

        request.state.guardrail_redactions = all_redactions
        if modified:
            new_body = json.dumps(payload).encode("utf-8")
            # Clear/update Starlette's cached body so downstream handlers read sanitized PII text.
            request._body = new_body  # noqa: SLF001

            async def _receive() -> dict[str, object]:
                return {"type": "http.request", "body": new_body, "more_body": False}

            request._receive = _receive  # noqa: SLF001

        return await call_next(request)
