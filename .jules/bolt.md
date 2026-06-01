## 2026-06-01 - Add caching to global factory functions
**Learning:** Reusing the HTTP connection pool instances implicitly via `functools.cache` on the factory functions (`get_scoring_algorithm` and `get_llm_provider`) reduces initialization and TLS setup overhead on repeat requests, while maintaining cache-clearing isolation per test.
**Action:** Next time when global factory functions retrieve connection-heavy external resource adapters, remember to apply `@functools.cache` for reuse combined with appropriate test cache clearing in conftest fixtures to prevent suite pollution.
