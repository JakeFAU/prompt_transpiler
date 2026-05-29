import pytest

from prompt_transpiler.llm.openai import _prepare_strict_schema


def test_prepare_strict_schema_malformed_properties():
    """
    Test edge case: A schema where 'properties' is not a dictionary.
    This ensures that we catch cases where an unexpectedly structured
    JSON schema causes a crash.
    """
    malformed_schema = {"type": "object", "properties": "not a dictionary"}

    with pytest.raises(AttributeError):
        _prepare_strict_schema(malformed_schema)
