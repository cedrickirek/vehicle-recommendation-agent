"""
Unit tests for the LLM provider module.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock

from llm.multi_provider import LLMProvider


class TestLLMProvider:
    """Tests for LLMProvider class."""

    @pytest.fixture
    def provider(self):
        """Create an LLMProvider with mocked clients."""
        with patch.dict('os.environ', {
            'OPENAI_API_KEY': 'test-key',
            'ANTHROPIC_API_KEY': 'test-key'
        }):
            with patch('llm.multi_provider.OpenAI') as MockOpenAI:
                with patch('llm.multi_provider.Anthropic') as MockAnthropic:
                    provider = LLMProvider()
                    return provider

    def test_initialization_default(self):
        """Test default initialization."""
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'test'}):
            with patch('llm.multi_provider.OpenAI'):
                provider = LLMProvider()
                assert provider.primary_provider == "openai"
                assert provider.fallback_provider == "anthropic"

    def test_initialization_custom(self):
        """Test custom initialization."""
        with patch.dict('os.environ', {'ANTHROPIC_API_KEY': 'test'}):
            with patch('llm.multi_provider.Anthropic'):
                provider = LLMProvider(
                    primary_provider="anthropic",
                    fallback_provider="openai"
                )
                assert provider.primary_provider == "anthropic"
                assert provider.fallback_provider == "openai"

    def test_estimate_tokens(self, provider):
        """Test token estimation."""
        text = "This is a test message with some words."
        tokens = provider.estimate_tokens(text)
        assert tokens > 0
        assert tokens < len(text)  # Tokens should be fewer than characters

    def test_calculate_cost(self, provider):
        """Test cost calculation."""
        cost = provider.calculate_cost("gpt-4-turbo-preview", 1000, 500)
        # 1000 input tokens at $10/1M = $0.01
        # 500 output tokens at $30/1M = $0.015
        expected = (1000 / 1_000_000 * 10.0) + (500 / 1_000_000 * 30.0)
        assert abs(cost - expected) < 0.0001

    def test_calculate_cost_unknown_model(self, provider):
        """Test cost calculation for unknown model."""
        cost = provider.calculate_cost("unknown-model", 1000, 500)
        assert cost == 0.0

    def test_generate_requires_prompt_or_messages(self, provider):
        """Test that generate requires either prompt or messages."""
        with pytest.raises(ValueError, match="Either prompt or messages"):
            provider.generate()

    def test_generate_with_prompt(self, provider):
        """Test generate with simple prompt."""
        # Mock the OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        mock_response.usage = Mock(prompt_tokens=10, completion_tokens=20)

        provider.openai_client = Mock()
        provider.openai_client.chat.completions.create.return_value = mock_response

        result = provider.generate(prompt="Hello")

        assert result["content"] == "Test response"
        assert "usage" in result
        assert result["usage"]["input_tokens"] == 10

    def test_generate_with_messages(self, provider):
        """Test generate with message list."""
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        mock_response.usage = Mock(prompt_tokens=10, completion_tokens=20)

        provider.openai_client = Mock()
        provider.openai_client.chat.completions.create.return_value = mock_response

        messages = [{"role": "user", "content": "Hello"}]
        result = provider.generate(messages=messages)

        assert result["content"] == "Test response"

    def test_generate_with_system_message(self, provider):
        """Test generate prepends system message."""
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test"))]
        mock_response.usage = Mock(prompt_tokens=10, completion_tokens=20)

        provider.openai_client = Mock()
        provider.openai_client.chat.completions.create.return_value = mock_response

        result = provider.generate(
            prompt="Hello",
            system_message="You are helpful"
        )

        # Verify system message was included in the call
        call_args = provider.openai_client.chat.completions.create.call_args
        messages = call_args[1]["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "You are helpful"

    def test_cost_tracking(self, provider):
        """Test that costs are tracked."""
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test"))]
        mock_response.usage = Mock(prompt_tokens=100, completion_tokens=50)

        provider.openai_client = Mock()
        provider.openai_client.chat.completions.create.return_value = mock_response

        initial_cost = provider.total_cost
        provider.generate(prompt="Test")

        assert provider.total_cost > initial_cost
        assert provider.request_count == 1

    def test_get_stats(self, provider):
        """Test getting usage statistics."""
        stats = provider.get_stats()

        assert "total_cost" in stats
        assert "request_count" in stats
        assert "token_usage" in stats
        assert "avg_cost_per_request" in stats

    def test_reset_stats(self, provider):
        """Test resetting statistics."""
        provider.total_cost = 1.0
        provider.request_count = 10
        provider.token_usage = {"input": 1000, "output": 500}

        provider.reset_stats()

        assert provider.total_cost == 0.0
        assert provider.request_count == 0
        assert provider.token_usage == {"input": 0, "output": 0}

    def test_fallback_on_primary_failure(self, provider):
        """Test fallback when primary provider fails."""
        # Make OpenAI fail
        provider.openai_client = Mock()
        provider.openai_client.chat.completions.create.side_effect = Exception("API Error")

        # Make Anthropic succeed
        mock_anthropic_response = Mock()
        mock_anthropic_response.content = [Mock(text="Fallback response")]
        mock_anthropic_response.usage = Mock(input_tokens=10, output_tokens=20)

        provider.anthropic_client = Mock()
        provider.anthropic_client.messages.create.return_value = mock_anthropic_response

        result = provider.generate(prompt="Test")

        assert result["content"] == "Fallback response"

    def test_both_providers_fail(self, provider):
        """Test error when both providers fail."""
        provider.openai_client = Mock()
        provider.openai_client.chat.completions.create.side_effect = Exception("OpenAI Error")

        provider.anthropic_client = Mock()
        provider.anthropic_client.messages.create.side_effect = Exception("Anthropic Error")

        with pytest.raises(RuntimeError, match="Both primary and fallback providers failed"):
            provider.generate(prompt="Test")


class TestLLMProviderPricing:
    """Tests for pricing calculations."""

    def test_gpt4_turbo_pricing(self):
        """Test GPT-4 Turbo pricing."""
        provider = LLMProvider.__new__(LLMProvider)
        provider.PRICING = LLMProvider.PRICING

        cost = provider.calculate_cost("gpt-4-turbo-preview", 1_000_000, 1_000_000)
        assert cost == 10.0 + 30.0  # $10 input + $30 output

    def test_gpt35_pricing(self):
        """Test GPT-3.5 Turbo pricing."""
        provider = LLMProvider.__new__(LLMProvider)
        provider.PRICING = LLMProvider.PRICING

        cost = provider.calculate_cost("gpt-3.5-turbo", 1_000_000, 1_000_000)
        assert cost == 0.5 + 1.5  # $0.50 input + $1.50 output

    def test_claude_sonnet_pricing(self):
        """Test Claude Sonnet pricing."""
        provider = LLMProvider.__new__(LLMProvider)
        provider.PRICING = LLMProvider.PRICING

        cost = provider.calculate_cost("claude-3-sonnet-20240229", 1_000_000, 1_000_000)
        assert cost == 3.0 + 15.0  # $3 input + $15 output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
