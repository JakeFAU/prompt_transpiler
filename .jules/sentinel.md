## 2026-05-28 - Dynamic SQL injection in Job Stores
**Vulnerability:** Dynamic column names used in f-string formatted UPDATE queries for DuckDB and SQLite.
**Learning:** Even internal usages of dynamic columns should be explicitly allowlisted when building string-based SQL queries, as attackers could exploit untrusted input to manipulate database structure.
**Prevention:** Use an explicit allowlist to sanitize and validate dictionary keys against expected columns before formatting them into a SQL query.
