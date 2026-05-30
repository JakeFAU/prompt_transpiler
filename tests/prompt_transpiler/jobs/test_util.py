import asyncio
import json

import pytest

from prompt_transpiler.jobs.util import json_loads, run_coroutine_sync


def test_json_loads_none():
    assert json_loads(None) is None


def test_json_loads_empty_string():
    assert json_loads("") is None


def test_json_loads_valid_json_dict():
    assert json_loads('{"key": "value"}') == {"key": "value"}


def test_json_loads_valid_json_list():
    assert json_loads('["a", "b", "c"]') == ["a", "b", "c"]


def test_json_loads_invalid_json():
    with pytest.raises(json.JSONDecodeError):
        json_loads('{"key": ')


def test_run_coroutine_sync_running_loop():
    """
    Test edge case where run_coroutine_sync is called while an event loop is already running.
    This exposes a hidden crack: the function raises a RuntimeError because asyncio
    does not allow calling run_until_complete when the loop is already running.
    """

    async def inner_coroutine():
        return "inner"

    async def main():
        with pytest.raises(
            RuntimeError, match="Cannot run the event loop while another loop is running"
        ):
            run_coroutine_sync(inner_coroutine())

    asyncio.run(main())
