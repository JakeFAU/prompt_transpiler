## 2026-06-02 - Caching LLM Provider Factory Functions
**Learning:** Factory functions returning stateless API clients (like LLM providers) should be cached using `@functools.cache` to reuse HTTP connection pools across the application lifecycle. This avoids significant TLS overhead on every API call.
**Action:** Always check if a factory function creates clients that make HTTP requests. If they are stateless and reusable, memoize them, but remember to add an `autouse=True` fixture in `conftest.py` calling `.cache_clear()` to prevent test suite pollution.
