"""HTTP request instrumentation for FastAPI."""

from time import perf_counter

from fastapi import Request

from src.monitoring.metrics import (
    HTTP_REQUEST_DURATION,
    HTTP_REQUESTS,
)


async def prometheus_middleware(request: Request, call_next):
    """Record HTTP request counts and response durations."""
    if request.url.path == "/metrics":
        return await call_next(request)

    started = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")

        HTTP_REQUESTS.labels(
            method=request.method,
            endpoint=endpoint,
            status_code=str(status_code),
        ).inc()

        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=endpoint,
        ).observe(perf_counter() - started)
