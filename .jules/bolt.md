
## 2025-05-28 - [Cache Stateless LLM API Clients]
**Learning:** [LLM API Clients, like the OpenAI and Anthropic SDKs, maintain internal HTTP connection pools to optimize performance. Repeatedly instantiating them across a project for every call bypasses this, causing severe TLS handshake and connection overhead.]
**Action:** [Use `@functools.cache` on factory functions (like `get_llm_provider`) that construct and return stateless SDK/API clients, guaranteeing that connections and sessions are shared across the application lifecycle. To avoid test isolation pollution, clear the cache using `<factory>.cache_clear()` via an `autouse=True` fixture in `conftest.py`.]
