"""FastAPI / Starlette middleware for OpenTelemetry HTTP span & context propagation."""

from __future__ import annotations

import time

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import SpanKind, Status, StatusCode, format_trace_id
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from llmops.observability.tracer import request_context


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Capture HTTP spans, propagate session/user headers, and attach ``X-Trace-ID``."""

    def __init__(
        self,
        app: ASGIApp,
        tracer_provider: TracerProvider | None = None,
    ) -> None:
        super().__init__(app)
        self._tracer_provider = tracer_provider

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Trace incoming HTTP requests and bind session/user contextvars."""
        provider = self._tracer_provider or trace.get_tracer_provider()
        tracer = provider.get_tracer("llmops.http")

        session_id = request.headers.get("x-session-id")
        user_id = request.headers.get("x-user-id")
        started = time.perf_counter()

        with (
            request_context(session_id=session_id, user_id=user_id),
            tracer.start_as_current_span(
                f"{request.method} {request.url.path}",
                kind=SpanKind.SERVER,
            ) as span,
        ):
            span.set_attribute("http.method", request.method)
            span.set_attribute("http.route", request.url.path)
            if session_id is not None:
                span.set_attribute("llm.session_id", session_id)
            if user_id is not None:
                span.set_attribute("llm.user_id", user_id)

            try:
                response = await call_next(request)
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

            latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
            span.set_attribute("http.status_code", response.status_code)
            span.set_attribute("http.latency_ms", latency_ms)

            trace_id = format_trace_id(span.get_span_context().trace_id)
            response.headers["X-Trace-ID"] = trace_id
            return response
