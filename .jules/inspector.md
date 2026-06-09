
## 2026-06-09 - OpenAI Empty Choices Edge Case
**Edge Case:** Mocked an unexpectedly empty 'choices' array in OpenAI API responses.
**Learning:** The adapter accesses response.choices[0], which results in an unhandled IndexError.
**Action:** Check other LLM adapters or external APIs for unhandled empty lists, as this indicates missing empty state testing.
