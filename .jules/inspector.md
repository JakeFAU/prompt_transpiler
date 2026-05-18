## 2025-05-20 - LLM Adjudicator Edge Case
**Edge Case:** The LLMAdjudicator returns valid JSON but it's a list, causing an AttributeError in _apply_numeric_scores due to `.get()`.
**Learning:** The LLMAdjudicator evaluation correctly wraps the processing in a generic try-except block, so even though the specific AttributeError/TypeError is raised during dictionary key access, the method fails safely by catching the exception and returning 0.0. This prevents pipeline crashes from weird LLM outputs.
**Action:** Always test LLM boundary handlers with valid JSON strings that do not map to the expected root type (e.g., list or bool).
