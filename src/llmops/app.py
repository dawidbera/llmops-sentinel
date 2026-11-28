"""FastAPI runtime demonstrating online observability and security guardrails."""

from __future__ import annotations

from fastapi import FastAPI, Request
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import format_trace_id
from pydantic import BaseModel, Field

from llmops.guardrails.middleware import GuardrailMiddleware
from llmops.observability.middleware import ObservabilityMiddleware
from llmops.observability.tracer import InMemoryLangfuseSink, LangfuseSink, trace_llm


class GenerateRequest(BaseModel):
    """Request payload for the traced generation endpoint."""

    prompt: str = Field(min_length=1)
    model: str = Field(default="gpt-4o")


class GenerateResponse(BaseModel):
    """Response payload returned by ``/api/v1/generate``."""

    output: str
    sanitized_prompt: str
    redactions: dict[str, int]
    trace_id: str | None = None


def create_app(
    tracer_provider: TracerProvider | None = None,
    langfuse_sink: LangfuseSink | None = None,
) -> FastAPI:
    """Construct FastAPI application wired with guardrails and OpenTelemetry tracing."""
    application = FastAPI(
        title="LLMOps & Observability Pipeline",
        version="0.1.0",
    )
    active_sink: LangfuseSink = langfuse_sink or InMemoryLangfuseSink()

    # Added first so ObservabilityMiddleware runs as the outermost wrapper.
    application.add_middleware(GuardrailMiddleware)
    application.add_middleware(ObservabilityMiddleware, tracer_provider=tracer_provider)

    @trace_llm(
        name="answer_generation",
        model="gpt-4o",
        sink=active_sink,
        tracer_provider=tracer_provider,
    )
    async def _run_generation(prompt: str, model: str) -> dict[str, object]:
        """Simulated deterministic LLM call wrapped by ``@trace_llm``."""
        return {
            "output": f"[{model}] Processed sanitized prompt: {prompt}",
            "ttft_ms": 12.5,
        }

    @application.get("/health")
    async def health() -> dict[str, str]:
        """Liveness check endpoint."""
        return {"status": "ok"}

    @application.post("/api/v1/generate", response_model=GenerateResponse)
    async def generate(payload: GenerateRequest, request: Request) -> GenerateResponse:
        """Execute input guardrails and traced generation."""
        result = await _run_generation(prompt=payload.prompt, model=payload.model)
        span_ctx = trace.get_current_span().get_span_context()
        trace_id = format_trace_id(span_ctx.trace_id) if span_ctx.is_valid else None
        redactions = getattr(request.state, "guardrail_redactions", {})
        return GenerateResponse(
            output=str(result["output"]),
            sanitized_prompt=payload.prompt,
            redactions=dict(redactions),
            trace_id=trace_id,
        )

    return application


app = create_app()
