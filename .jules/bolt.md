
## 2026-06-06 - Reuse HTTP connections for LLM providers
**Learning:** Constructing LLM API clients repeatedly creates unnecessary TLS/connection overhead on every generation. Caching the factory prevents this by reusing connection pools.
**Action:** Use `@functools.cache` on stateless API client factory methods to maintain connection reuse globally.
