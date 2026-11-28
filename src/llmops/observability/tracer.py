"""OpenTelemetry and Langfuse tracing decorators and context propagation."""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ParamSpec, Protocol, TypeVar

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Status, StatusCode, format_span_id, format_trace_id

from llmops.models import TraceMetadata
from llmops.observability.pricing import estimate_cost_usd, estimate_token_count

P = ParamSpec("P")
R = TypeVar("R")

_SESSION_ID_CTX: ContextVar[str | None] = ContextVar("llmops_session_id", default=None)
_USER_ID_CTX: ContextVar[str | None] = ContextVar("llmops_user_id", default=None)


class LangfuseSink(Protocol):
    """Sink interface for recording structured LLM trace metadata."""

    def record(self, trace_meta: TraceMetadata) -> None:
        """Persist or forward a completed ``TraceMetadata`` record."""
        ...


class InMemoryLangfuseSink:
    """In-memory trace collector used for tests and local inspection."""

    def __init__(self) -> None:
        self.records: list[TraceMetadata] = []

    def record(self, trace_meta: TraceMetadata) -> None:
        """Store trace metadata in memory."""
        self.records.append(trace_meta)

    def clear(self) -> None:
        """Clear all captured trace records."""
        self.records.clear()


class LangfuseSdkSink:
    """Optional Langfuse Python SDK adapter initialized from environment variables."""

    def __init__(self) -> None:
        langfuse_mod: Any = importlib.import_module("langfuse")
        self._client: Any = langfuse_mod.Langfuse()

    def record(self, trace_meta: TraceMetadata) -> None:
        """Send generation event to Langfuse server via official SDK."""
        trace_obj = self._client.trace(
            id=trace_meta.trace_id,
            name=trace_meta.name,
            session_id=trace_meta.session_id,
            user_id=trace_meta.user_id,
        )
        trace_obj.generation(
            name=trace_meta.name,
            model=trace_meta.model,
            input=trace_meta.input_payload,
            output=trace_meta.output_payload,
            usage={
                "input": trace_meta.prompt_tokens,
                "output": trace_meta.completion_tokens,
                "unit": "TOKENS",
                "total_cost": trace_meta.total_cost_usd,
            },
            metadata={
                "span_id": trace_meta.span_id,
                "latency_ms": trace_meta.latency_ms,
                "ttft_ms": trace_meta.ttft_ms,
            },
        )


def get_current_session_id() -> str | None:
    """Return active session identifier from contextvars."""
    return _SESSION_ID_CTX.get()


def get_current_user_id() -> str | None:
    """Return active user identifier from contextvars."""
    return _USER_ID_CTX.get()


@contextmanager
def request_context(
    session_id: str | None = None,
    user_id: str | None = None,
) -> Iterator[None]:
    """Bind ``session_id`` and ``user_id`` for nested traced LLM calls."""
    session_token = _SESSION_ID_CTX.set(session_id)
    user_token = _USER_ID_CTX.set(user_id)
    try:
        yield
    finally:
        _SESSION_ID_CTX.reset(session_token)
        _USER_ID_CTX.reset(user_token)


def configure_tracer_provider(
    service_name: str = "llmops-pipeline",
    otlp_endpoint: str | None = None,
    exporter: SpanExporter | None = None,
    set_global: bool = False,
) -> TracerProvider:
    """Create and configure an OpenTelemetry ``TracerProvider``.

    Args:
        service_name: Logical service name attached to the OTel resource.
        otlp_endpoint: Optional OTLP HTTP endpoint (falls back to
            ``OTEL_EXPORTER_OTLP_ENDPOINT`` when provided in environment).
        exporter: Custom ``SpanExporter`` (e.g., ``InMemorySpanExporter`` for tests).
        set_global: Whether to register as the global OpenTelemetry tracer provider.
    """
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    else:
        endpoint = otlp_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        if endpoint:
            otlp_exporter = OTLPSpanExporter(endpoint=endpoint)
            provider.add_span_processor(BatchSpanProcessor(otlp_exporter))

    if set_global:
        trace.set_tracer_provider(provider)

    return provider


def _serialize_payload(value: Any) -> str:
    """Safely convert arguments or return values to a compact JSON/string representation."""
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except TypeError:
        return str(value)


def _extract_usage_and_output(result: Any, prompt_text: str) -> tuple[int, int, str, float | None]:
    """Extract token counts, output string, and optional TTFT from a wrapped result."""
    output_text = _serialize_payload(result) if not isinstance(result, str) else result
    ttft_ms: float | None = None

    if isinstance(result, dict):
        usage = result.get("usage")
        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("prompt_tokens", estimate_token_count(prompt_text)))
            completion_tokens = int(
                usage.get("completion_tokens", estimate_token_count(output_text))
            )
        else:
            prompt_tokens = estimate_token_count(prompt_text)
            completion_tokens = estimate_token_count(output_text)
        if result.get("ttft_ms") is not None:
            ttft_ms = float(result["ttft_ms"])
        if isinstance(result.get("output"), str):
            output_text = result["output"]
        return prompt_tokens, completion_tokens, output_text, ttft_ms

    return (
        estimate_token_count(prompt_text),
        estimate_token_count(output_text),
        output_text,
        ttft_ms,
    )


def trace_llm(
    *,
    name: str,
    model: str = "gpt-4o",
    sink: LangfuseSink | None = None,
    tracer_provider: TracerProvider | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator tracing sync or async LLM calls via OpenTelemetry and Langfuse sinks.

    Captures ``trace_id``, ``span_id``, ``session_id``, ``user_id``, token counts,
    estimated USD cost, execution latency, and serialized input/output payloads.
    """

    def _get_tracer() -> trace.Tracer:
        provider = tracer_provider or trace.get_tracer_provider()
        return provider.get_tracer("llmops.observability")

    def _finalize_span(
        span: trace.Span,
        input_payload: str,
        result: Any,
        started: float,
    ) -> None:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
        prompt_tokens, completion_tokens, output_payload, ttft_ms = _extract_usage_and_output(
            result, input_payload
        )
        total_cost = estimate_cost_usd(model, prompt_tokens, completion_tokens)

        ctx = span.get_span_context()
        trace_id = format_trace_id(ctx.trace_id)
        span_id = format_span_id(ctx.span_id)
        session_id = get_current_session_id()
        user_id = get_current_user_id()

        span.set_attribute("llm.name", name)
        span.set_attribute("llm.model", model)
        span.set_attribute("llm.trace_id", trace_id)
        if session_id is not None:
            span.set_attribute("llm.session_id", session_id)
        if user_id is not None:
            span.set_attribute("llm.user_id", user_id)
        span.set_attribute("llm.usage.prompt_tokens", prompt_tokens)
        span.set_attribute("llm.usage.completion_tokens", completion_tokens)
        span.set_attribute("llm.cost.total_usd", total_cost)
        span.set_attribute("llm.latency_ms", latency_ms)
        if ttft_ms is not None:
            span.set_attribute("llm.ttft_ms", ttft_ms)
        span.set_attribute("llm.input_payload", input_payload)
        span.set_attribute("llm.output_payload", output_payload)

        if sink is not None:
            sink.record(
                TraceMetadata(
                    trace_id=trace_id,
                    span_id=span_id,
                    name=name,
                    model=model,
                    session_id=session_id,
                    user_id=user_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_cost_usd=total_cost,
                    latency_ms=latency_ms,
                    ttft_ms=ttft_ms,
                    input_payload=input_payload,
                    output_payload=output_payload,
                )
            )

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                input_payload = _serialize_payload({"args": args, "kwargs": kwargs})
                started = time.perf_counter()
                with _get_tracer().start_as_current_span(f"llm.{name}") as span:
                    try:
                        result = await func(*args, **kwargs)
                    except Exception as exc:
                        span.record_exception(exc)
                        span.set_status(Status(StatusCode.ERROR, str(exc)))
                        raise
                    _finalize_span(span, input_payload, result, started)
                    return result

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            input_payload = _serialize_payload({"args": args, "kwargs": kwargs})
            started = time.perf_counter()
            with _get_tracer().start_as_current_span(f"llm.{name}") as span:
                try:
                    result = func(*args, **kwargs)
                except Exception as exc:
                    span.record_exception(exc)
                    span.set_status(Status(StatusCode.ERROR, str(exc)))
                    raise
                _finalize_span(span, input_payload, result, started)
                return result

        return sync_wrapper

    return decorator
