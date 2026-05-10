"""
Ollama LLM backend implementation.
"""

import asyncio
import logging
from typing import Optional

import httpx

from ..config import OLLAMA_URL

logger = logging.getLogger(__name__)

# Default values if they can't be imported from ..backends
DEFAULT_LLM_MAX_TOKENS = 512
DEFAULT_LLM_TEMPERATURE = 0.7


class OllamaLLMBackend:
    """LLM backend that delegates to a local Ollama instance."""

    def __init__(self, model_name: str = "llama3"):
        self.model_name = model_name
        self._current_model_name: Optional[str] = None
        self._is_loaded = False

    @property
    def model_size(self) -> str:
        """Alias for model_name to match LLMBackend protocol."""
        return self.model_name

    def _is_model_cached(self, model_size: str) -> bool:
        """
        For Ollama, we don't have a local cache directory in the same way,
        but we can check if it's already pulled. For now, return True to 
        avoid the download-checking logic in routes/llm.py.
        """
        return True

    def is_loaded(self) -> bool:
        return self._is_loaded

    async def load_model(self, model_size: Optional[str] = None) -> None:
        """
        Check if the model is available in Ollama.
        For Ollama, we use 'model_size' as the model name (e.g. 'llama3').
        """
        if model_size is None:
            model_size = self.model_name

        # For Ollama, loading is just ensuring we can talk to it and it has the model
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{OLLAMA_URL}/api/tags")
                if response.status_code == 200:
                    models = response.json().get("models", [])
                    available_names = [m["name"] for m in models]
                    # Check for exact match or match without tag (e.g. 'llama3' matches 'llama3:latest')
                    if model_size in available_names or any(m.startswith(f"{model_size}:") for m in available_names):
                        self._is_loaded = True
                        self._current_model_name = model_size
                        self.model_name = model_size
                        logger.info("Ollama model '%s' is available", model_size)
                        return

                logger.info("Ollama model '%s' not found. Attempting to pull...", model_size)
                async with httpx.AsyncClient(timeout=600.0) as pull_client:
                    # Pulling can take a long time, so we use a long timeout
                    async with pull_client.stream("POST", f"{OLLAMA_URL}/api/pull", json={"name": model_size}) as pull_response:
                        pull_response.raise_for_status()
                        async for line in pull_response.aiter_lines():
                            if line:
                                try:
                                    import json
                                    status = json.loads(line)
                                    if "status" in status:
                                        logger.info("Ollama pull status: %s", status["status"])
                                except Exception:
                                    pass
                
                self._is_loaded = True
                self._current_model_name = model_size
                self.model_name = model_size
                logger.info("Ollama model '%s' pulled successfully", model_size)
                return

        except Exception as e:
            logger.error("Failed to connect to Ollama at %s: %s", OLLAMA_URL, e)
            # We still set it as the current model, but generate will fail if Ollama is down
            self._current_model_name = model_size
            self.model_name = model_size
            self._is_loaded = False

    def unload_model(self) -> None:
        self._is_loaded = False
        self._current_model_name = None

    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        model_size: Optional[str] = None,
        examples: Optional[list[tuple[str, str]]] = None,
    ) -> str:
        if model_size and model_size != self._current_model_name:
            await self.load_model(model_size)

        model_to_use = model_size or self.model_name

        messages = []
        if system:
            messages.append({"role": "system", "content": system})

        if examples:
            for user_text, assistant_text in examples:
                messages.append({"role": "user", "content": user_text})
                messages.append({"role": "assistant", "content": assistant_text})

        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model_to_use,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"{OLLAMA_URL}/api/chat",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                return data["message"]["content"].strip()
        except Exception as e:
            logger.error("Ollama generate failed: %s", e)
            raise RuntimeError(f"Ollama generation failed: {e}")
