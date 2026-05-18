
## 2026-05-18 - Missing Exception Documentation in Core Roles
**Drift Found:** The core pipeline roles (Decompiler, Architect, Historian, Judge) were raising custom exceptions (DecompilationError, ArchitectureError, ProviderError, EvaluationError) but failing to document them in the `Raises:` blocks of their docstrings.
**Learning:** A recurring pattern where developers forget to document exception side-effects, relying only on type hints for inputs/outputs.
**Action:** Consistently verify that custom exceptions raised in methods are explicitly documented with a `Raises:` block in the Google docstring format to assist future developers.
