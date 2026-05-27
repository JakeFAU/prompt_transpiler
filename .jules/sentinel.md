## 2026-05-27 - Fix SQL injection vector in JobStore and local bind interface
**Vulnerability:** Unvalidated inputs were passed into SQL string literals for column names in JobStore dynamically, which is vulnerable to SQL Injection. The API development server listened on 0.0.0.0 by default.
**Learning:** Even though `_to_update_clause()` was only used internally, failing to sanitize dynamic SQL column creation resulted in potential exploitation if unsanitized data were fed into arbitrary keyword arguments (`**fields`).
**Prevention:** Add explicit `allowed_columns` validations whenever generating SQL query strings dynamically. For local developer server setups, restrict binding defaults to `127.0.0.1` unless overridden.
