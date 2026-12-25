"""Construct the chat model, handling OpenAI reasoning models that reject a custom temperature."""

from langchain_openai import ChatOpenAI

# Model families that only accept the default temperature and use reasoning effort instead.
REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")


def make_llm(model: str, temperature: float = 0.0, reasoning_effort: str | None = None) -> ChatOpenAI:
    if model.startswith(REASONING_PREFIXES):
        kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        return ChatOpenAI(model=model, **kwargs)
    return ChatOpenAI(model=model, temperature=temperature)
