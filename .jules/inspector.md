## 2026-05-21 - Edge case: LLMAdjudicator with non-dictionary valid JSON
**Edge Case:** The LLMAdjudicator receives valid JSON but the JSON parses to a list or boolean, instead of a dictionary.
**Learning:** Internal methods within `LLMAdjudicator` fail with an `AttributeError` or `TypeError`, but the outer `evaluate()` method catches the generic exception and safely returns `0.0`.
**Action:** Test for unexpected data types within JSON parsing when evaluating outputs.
