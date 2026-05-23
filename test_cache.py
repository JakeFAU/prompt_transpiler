import functools
import sys
import os

os.environ["PROMPT_TRANSPILER_OPENAI_API_KEY"] = "dummy"

from prompt_transpiler.llm.factory import get_llm_provider

# Test caching
adapter1 = get_llm_provider("openai")
adapter2 = get_llm_provider("openai")
print(adapter1 is adapter2)
