## 2024-05-24 - LLM Adjudicator Unexpected JSON Type
**Edge Case:** Tested how LLMAdjudicator handles valid JSON that parses to a list `[1, 2, 3]` instead of a dictionary.
**Learning:** Internal methods fail with an AttributeError when trying to call `.get()` on a list, but the outer `evaluate()` method catches the generic exception and safely catches it and safely returns 0.0.
**Action:** Always test JSON parsers with unexpected valid JSON types (lists, booleans) to ensure robust type handling.
