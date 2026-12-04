import asyncio
import json
import re
from typing import Any, Dict, Optional


DEFAULT_GPT_ENGINE = "gpt-5.6-sol"
DEFAULT_REASONING_EFFORT = "medium"


def parse_llm_json(text: str) -> Dict[str, Any]:
    """Parse JSON from either a raw JSON response or the final fenced JSON block."""

    text = str(text).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fenced_blocks = re.findall(
        r"```(?:json)?\s*(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    for block in reversed(fenced_blocks):
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        parsed = json.loads(text[first_brace : last_brace + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from LLM response: {text[:500]}")


def call_gpt_json(
    prompt: str,
    *,
    engine: str = DEFAULT_GPT_ENGINE,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    max_attempts: int = 4,
) -> Dict[str, Any]:
    try:
        from paw.foundation_model.gpt import get_chat_completions
    except Exception as exc:
        raise RuntimeError(
            "Could not import the PAW GPT helper. Install project GPT dependencies "
            "(for example requirements.txt, including tiktoken/openai) before running "
            "the symbolic planning translators."
        ) from exc

    messages = [{"role": "user", "content": prompt}]
    last_error: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            response = get_chat_completions(
                messages,
                engine=engine,
                reasoning_effort=reasoning_effort,
                temperature=0.0,
                seed=attempt,
            )
            if not response:
                raise RuntimeError("GPT helper returned no response")
            return parse_llm_json(response[0])
        except Exception as exc:
            last_error = exc
            print(f"[symbolic_planning] GPT JSON call failed on attempt {attempt + 1}: {exc}")
    raise RuntimeError(f"Failed to get valid JSON from GPT after {max_attempts} attempts") from last_error


async def call_gpt_json_async(
    prompt: str,
    *,
    engine: str = DEFAULT_GPT_ENGINE,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    max_attempts: int = 4,
) -> Dict[str, Any]:
    try:
        from paw.foundation_model.gpt_async import get_chat_completions_async
    except Exception as exc:
        raise RuntimeError(
            "Could not import the PAW async GPT helper. Install project GPT dependencies "
            "(for example requirements.txt, including tiktoken/openai) before running "
            "the symbolic planning translators."
        ) from exc

    messages = [{"role": "user", "content": prompt}]
    last_error: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            response = await get_chat_completions_async(
                messages,
                engine=engine,
                reasoning_effort=reasoning_effort,
                temperature=0.0,
                seed=attempt,
            )
            if not response:
                raise RuntimeError("Async GPT helper returned no response")
            return parse_llm_json(response[0])
        except Exception as exc:
            last_error = exc
            print(f"[symbolic_planning] Async GPT JSON call failed on attempt {attempt + 1}: {exc}")
            await asyncio.sleep(1)
    raise RuntimeError(f"Failed to get valid JSON from GPT after {max_attempts} attempts") from last_error
