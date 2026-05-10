"""
LLM inference module - delegates to backend abstraction layer.
"""

from typing import Optional
from ..backends import get_llm_backend, get_llm_backend_for_engine, LLMBackend


def get_llm_model(engine: Optional[str] = None) -> LLMBackend:
    """Get LLM backend instance (MLX, PyTorch or Ollama based on platform/engine)."""
    if engine:
        return get_llm_backend_for_engine(engine)
    return get_llm_backend()


def unload_llm_model() -> None:
    """Unload LLM model to free memory."""
    get_llm_backend().unload_model()
