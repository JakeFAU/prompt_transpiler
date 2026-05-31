## 2026-05-31 - Cache factory functions returning stateless API clients
**Learning:** Instantiating LLM providers via a globally accessed factory function without caching causes repeated object creation and misses out on reusing HTTP connection pools, adding significant TLS overhead on every API call.
**Action:** Use `@functools.cache` on such factory functions to reuse connections, but ensure an `autouse=True` fixture is added in `conftest.py` calling `cache_clear()` to prevent test suite pollution.
