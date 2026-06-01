
## 2026-06-01 - Empty Choices Array
**Edge Case:** The external API returns a valid `ChatCompletion` structure but the `choices` list is empty.
**Learning:** The system relies on `response.choices[0]` and will raise an `IndexError` which bubbles up, potentially breaking the compilation job pipeline if uncaught.
**Action:** Add tests for unexpected empty lists in external API boundaries.
