"""LLM Factory for creating LangChain chat models."""

import os
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel


class LLMFactory:
    """Factory for creating LLM instances with different providers."""

    @staticmethod
    def create(
        provider: str,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs
    ) -> BaseChatModel:
        """Create an LLM instance based on provider.
        
        Args:
            provider: LLM provider - "gemini", "openai", or "grok"
            model: Model name (e.g., "gemini-2.0-flash", "gpt-4", "grok-2-latest")
            api_key: API key (falls back to env vars)
            base_url: Base URL for API (needed for Grok)
            **kwargs: Additional arguments for the model
            
        Returns:
            LangChain chat model instance
        """
        provider = provider.lower()
        
        if provider == "gemini":
            return LLMFactory._create_gemini(model, api_key, **kwargs)
        elif provider in ("openai", "grok"):
            return LLMFactory._create_openai(model, api_key, base_url, **kwargs)
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'gemini' or 'openai'.")

    @staticmethod
    def _create_gemini(
        model: str, 
        api_key: Optional[str] = None,
        **kwargs
    ) -> BaseChatModel:
        """Create Gemini model via langchain-google-genai."""
        from langchain_google_genai import ChatGoogleGenerativeAI
        
        api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Google API key required. Set GOOGLE_API_KEY env var or pass api_key.")
        
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=kwargs.get("temperature", 0.1),
            **kwargs
        )

    @staticmethod
    def _create_openai(
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs
    ) -> BaseChatModel:
        """Create OpenAI-compatible model (OpenAI, Grok, etc.)."""
        from langchain_openai import ChatOpenAI
        
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("API key required. Set OPENAI_API_KEY env var or pass api_key.")
        
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=kwargs.get("temperature", 0.1),
            **kwargs
        )
