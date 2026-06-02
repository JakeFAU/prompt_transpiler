## 2026-06-02 - [SQLi via dynamic columns]
**Vulnerability:** String-based query construction without allowlisting in `_to_update_clause`
**Learning:** Dynamic kwargs update patterns are susceptible to SQLi if keys aren't strictly checked against an allowlist.
**Prevention:** Always strict-check dictionary keys against an allowlist before using them in f-strings.
