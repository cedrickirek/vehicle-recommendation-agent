"""
Multi-provider LLM integration with fallback support.
Supports OpenAI and Anthropic with automatic failover.
"""
import os
import json
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime
import tiktoken
from tenacity import retry, stop_after_attempt, wait_exponential

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None

logger = logging.getLogger(__name__)


class LLMProvider:
    """Multi-provider LLM client with cost tracking and fallback support."""

    # Pricing per 1M tokens (as of Jan 2024)
    PRICING = {
        "gpt-4-turbo-preview": {"input": 10.0, "output": 30.0},
        "gpt-4": {"input": 30.0, "output": 60.0},
        "gpt-3.5-turbo": {"input": 0.5, "output": 1.5},
        "claude-3-opus-20240229": {"input": 15.0, "output": 75.0},
        "claude-3-sonnet-20240229": {"input": 3.0, "output": 15.0},
        "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
    }

    def __init__(
        self,
        primary_provider: str = "openai",
        fallback_provider: Optional[str] = "anthropic",
        primary_model: str = "gpt-4-turbo-preview",
        fallback_model: str = "claude-3-sonnet-20240229",
        enable_cost_tracking: bool = True
    ):
        """
        Initialize LLM provider with fallback support.

        Args:
            primary_provider: Primary LLM provider (openai or anthropic)
            fallback_provider: Fallback provider if primary fails
            primary_model: Model to use for primary provider
            fallback_model: Model to use for fallback provider
            enable_cost_tracking: Track token usage and costs
        """
        self.primary_provider = primary_provider
        self.fallback_provider = fallback_provider
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.enable_cost_tracking = enable_cost_tracking

        # Initialize clients
        self.openai_client = None
        self.anthropic_client = None

        if primary_provider == "openai" or fallback_provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key and OpenAI:
                self.openai_client = OpenAI(api_key=api_key)
                logger.info("OpenAI client initialized")

        if primary_provider == "anthropic" or fallback_provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if api_key and Anthropic:
                self.anthropic_client = Anthropic(api_key=api_key)
                logger.info("Anthropic client initialized")

        # Cost tracking
        self.total_cost = 0.0
        self.request_count = 0
        self.token_usage = {"input": 0, "output": 0}

    def estimate_tokens(self, text: str, model: str = "gpt-4") -> int:
        """Estimate token count for text."""
        try:
            encoding = tiktoken.encoding_for_model(model)
            return len(encoding.encode(text))
        except Exception:
            # Fallback: rough estimate (1 token ≈ 4 characters)
            return len(text) // 4

    def calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost for token usage."""
        if model not in self.PRICING:
            logger.warning(f"Unknown model for pricing: {model}")
            return 0.0

        pricing = self.PRICING[model]
        cost = (input_tokens / 1_000_000 * pricing["input"] +
                output_tokens / 1_000_000 * pricing["output"])
        return cost

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _call_openai(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        json_mode: bool = False
    ) -> Dict[str, Any]:
        """Call OpenAI API with retry logic."""
        if not self.openai_client:
            raise ValueError("OpenAI client not initialized")

        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = self.openai_client.chat.completions.create(**kwargs)

        return {
            "content": response.choices[0].message.content,
            "model": model,
            "usage": {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens
            }
        }

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _call_anthropic(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        json_mode: bool = False
    ) -> Dict[str, Any]:
        """Call Anthropic API with retry logic."""
        if not self.anthropic_client:
            raise ValueError("Anthropic client not initialized")

        # Extract system message if present
        system_message = None
        filtered_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_message = msg["content"]
            else:
                filtered_messages.append(msg)

        kwargs = {
            "model": model,
            "messages": filtered_messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        if system_message:
            kwargs["system"] = system_message

        response = self.anthropic_client.messages.create(**kwargs)

        return {
            "content": response.content[0].text,
            "model": model,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens
            }
        }

    def generate(
        self,
        prompt: str = None,
        messages: List[Dict[str, str]] = None,
        system_message: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        json_mode: bool = False
    ) -> Dict[str, Any]:
        """
        Generate completion using primary provider with fallback.

        Args:
            prompt: Simple prompt string (will be converted to messages)
            messages: List of message dicts with 'role' and 'content'
            system_message: System message to prepend
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            json_mode: Request JSON output format

        Returns:
            Dict with 'content', 'model', 'usage', and 'cost'
        """
        # Prepare messages
        if messages is None:
            if prompt is None:
                raise ValueError("Either prompt or messages must be provided")
            messages = [{"role": "user", "content": prompt}]

        if system_message:
            messages = [{"role": "system", "content": system_message}] + messages

        # Try primary provider
        result = None
        error = None

        try:
            if self.primary_provider == "openai":
                result = self._call_openai(messages, self.primary_model, temperature, max_tokens, json_mode)
                logger.info(f"OpenAI call successful with model {self.primary_model}")
            elif self.primary_provider == "anthropic":
                result = self._call_anthropic(messages, self.primary_model, temperature, max_tokens, json_mode)
                logger.info(f"Anthropic call successful with model {self.primary_model}")
        except Exception as e:
            error = e
            logger.warning(f"Primary provider ({self.primary_provider}) failed: {e}")

        # Try fallback if primary failed
        if result is None and self.fallback_provider:
            try:
                if self.fallback_provider == "openai":
                    result = self._call_openai(messages, self.fallback_model, temperature, max_tokens, json_mode)
                    logger.info(f"Fallback to OpenAI successful with model {self.fallback_model}")
                elif self.fallback_provider == "anthropic":
                    result = self._call_anthropic(messages, self.fallback_model, temperature, max_tokens, json_mode)
                    logger.info(f"Fallback to Anthropic successful with model {self.fallback_model}")
            except Exception as e:
                logger.error(f"Fallback provider ({self.fallback_provider}) also failed: {e}")
                raise RuntimeError(f"Both primary and fallback providers failed") from error

        if result is None:
            raise RuntimeError(f"LLM generation failed: {error}")

        # Track costs
        if self.enable_cost_tracking:
            cost = self.calculate_cost(
                result["model"],
                result["usage"]["input_tokens"],
                result["usage"]["output_tokens"]
            )
            result["cost"] = cost
            self.total_cost += cost
            self.token_usage["input"] += result["usage"]["input_tokens"]
            self.token_usage["output"] += result["usage"]["output_tokens"]
            self.request_count += 1

            logger.info(
                f"Request {self.request_count}: ${cost:.4f} "
                f"({result['usage']['input_tokens']} in, {result['usage']['output_tokens']} out)"
            )

        return result

    def get_stats(self) -> Dict[str, Any]:
        """Get usage statistics."""
        return {
            "total_cost": self.total_cost,
            "request_count": self.request_count,
            "token_usage": self.token_usage,
            "avg_cost_per_request": self.total_cost / max(self.request_count, 1)
        }

    def reset_stats(self):
        """Reset usage statistics."""
        self.total_cost = 0.0
        self.request_count = 0
        self.token_usage = {"input": 0, "output": 0}
