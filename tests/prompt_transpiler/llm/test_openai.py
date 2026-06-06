from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock

import pytest

from prompt_transpiler.llm.openai import OpenAIAdapter, _prepare_strict_schema


@pytest.fixture(autouse=True)
def mock_settings(mocker):
    mock_conf = mocker.patch("prompt_transpiler.llm.openai.settings")
    mock_conf.OPENAI_API_KEY = "sk-test-key"
    mock_conf.OPENAI.TEMPERATURE = 0.0
    return mock_conf


@pytest.fixture
def mock_openai(mocker):
    # Mock the class itself so when instantiated it returns our mock object
    return mocker.patch("prompt_transpiler.llm.openai.openai.AsyncOpenAI")


@pytest.mark.asyncio
async def test_generate_simple(mock_openai):
    """Test simple text generation."""
    # Setup the mock client instance
    mock_client_instance = mock_openai.return_value

    # Setup the response structure
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content="Generated response"))]
    mock_completion.usage = MagicMock(
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        model_dump=lambda: {"total_tokens": 15},
    )
    mock_completion.id = "test-id"

    # Mock the async create method
    mock_client_instance.chat.completions.create = AsyncMock(return_value=mock_completion)

    adapter = OpenAIAdapter()
    response = await adapter.generate(
        system_prompt="System", user_prompt="User", model_name="gpt-4", config={"max_tokens": 100}
    )

    assert response.content == "Generated response"
    mock_client_instance.chat.completions.create.assert_called_once()

    call_kwargs = mock_client_instance.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "gpt-4"
    assert call_kwargs["messages"] == [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "User"},
    ]
    assert call_kwargs["max_tokens"] == 100  # noqa: PLR2004


@pytest.mark.asyncio
async def test_generate_with_schema(mock_openai):
    """Test generation with JSON schema enforcement."""
    mock_client_instance = mock_openai.return_value

    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content="{}"))]
    mock_completion.usage = MagicMock(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    mock_client_instance.chat.completions.create = AsyncMock(return_value=mock_completion)

    adapter = OpenAIAdapter()
    response_schema = {
        "type": "object",
        "properties": {
            "foo": {"type": "string"},
            "nested": {"type": "object", "properties": {"bar": {"type": "number"}}},
        },
    }
    original_schema = deepcopy(response_schema)

    await adapter.generate(
        system_prompt="System",
        user_prompt="User",
        model_name="gpt-4",
        config={},
        response_schema=response_schema,
    )

    call_kwargs = mock_client_instance.chat.completions.create.call_args.kwargs
    assert "response_format" in call_kwargs
    assert call_kwargs["response_format"]["type"] == "json_schema"
    enforced_schema = call_kwargs["response_format"]["json_schema"]["schema"]
    assert enforced_schema["additionalProperties"] is False
    assert enforced_schema["properties"]["nested"]["additionalProperties"] is False
    assert enforced_schema["required"] == ["foo", "nested"]
    # Ensure original schema is untouched
    assert "additionalProperties" not in original_schema


def test_prepare_strict_schema_deeply_nested_empty():
    """
    Edge Case: The schema is a deeply nested, unexpectedly empty JSON structure.
    We test `_prepare_strict_schema` to ensure it safely handles empty dicts
    and lists without crashing, correctly attaching strict mode rules like
    `additionalProperties: False` and empty `required` arrays when applicable.
    """
    empty_schema = {
        "type": "object",
        "properties": {
            "empty_nested": {"type": "object"},
            "empty_list": {"type": "array", "items": {"type": "object"}},
            "complex_empty": {"anyOf": [{"type": "object"}]},
        },
    }

    strict_schema = _prepare_strict_schema(empty_schema)

    assert strict_schema["additionalProperties"] is False
    assert "required" in strict_schema

    properties = strict_schema.get("properties", {})
    assert properties["empty_nested"]["additionalProperties"] is False
    assert "required" not in properties["empty_nested"]  # Because no properties defined
    assert properties["empty_list"]["items"]["additionalProperties"] is False
    assert properties["complex_empty"]["anyOf"][0]["additionalProperties"] is False


@pytest.mark.asyncio
async def test_available_models(mock_openai):
    """Test fetching available models."""
    mock_client_instance = mock_openai.return_value

    # Mock model list response
    mock_model1 = MagicMock(id="gpt-4")
    mock_model2 = MagicMock(id="gpt-3.5-turbo")
    mock_model3 = MagicMock(id="dall-e-3")  # Should be filtered out

    mock_pager = MagicMock()
    mock_pager.data = [mock_model1, mock_model2, mock_model3]

    mock_client_instance.models.list = AsyncMock(return_value=mock_pager)

    adapter = OpenAIAdapter()
    models = await adapter.available_models()

    assert "gpt-4" in models
    assert "gpt-3.5-turbo" in models
    assert "dall-e-3" not in models
