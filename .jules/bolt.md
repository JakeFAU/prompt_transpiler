## 2026-05-30 - Cache stateless LLM providers
**Learning:** Factory functions returning stateless API clients (like LLM adapters) should use @functools.cache to reuse HTTP connection pools across the app lifecycle, significantly reducing TLS handshake and connection overhead on every API call. When caching global state, we must add an autouse fixture in conftest.py to explicitly call cache_clear() to avoid test suite pollution.
**Action:** Use @functools.cache on stateless factories and clear the cache in tests.
