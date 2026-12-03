"""Langfuse tracing. No-ops cleanly when keys are not configured."""
import os

try:
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        from langfuse import observe  # type: ignore
        ENABLED = True
    else:
        raise ImportError
except Exception:  # pragma: no cover
    ENABLED = False

    def observe(*args, **kwargs):  # type: ignore
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn
