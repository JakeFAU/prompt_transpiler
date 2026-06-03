
## 2026-06-03 - Validate dynamic SQL columns
**Vulnerability:** SQL injection vector through string-based query construction when building UPDATE statements.
**Learning:** Dynamic column names in SQL updates must be explicitly validated against an allowlist, as parameterized queries only protect values, not identifiers.
**Prevention:** Always use a strict allowlist (e.g. `frozenset`) to validate column names before formatting them into SQL strings.
