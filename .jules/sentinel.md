## 2026-05-30 - Fix SQLi, Try-Except-Pass, and Dev Server Binding
**Vulnerability:** Found B608 (SQL injection vector in dynamic update query), B110 (try-except-pass in `__del__` method), and B104 (binding dev server to `0.0.0.0`).
**Learning:** Even internal query builders can be flagged for SQLi if keys aren't validated. Using `try: ... except Exception: pass` suppresses errors silently. Defaulting dev servers to `0.0.0.0` exposes them to the network.
**Prevention:** Validate dynamic SQL columns against an explicit allowlist (and use `# nosec` only after validation). Replace try-except-pass with `contextlib.suppress`. Always default dev server binds to `127.0.0.1`.
