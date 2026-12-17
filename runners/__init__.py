"""finprompt runners: adapters, cache, budget and orchestration.

Importing this package must stay light: heavy libraries (torch, vllm,
transformers, openai, anthropic) are imported lazily inside adapters.
"""

__version__ = "1.0"
