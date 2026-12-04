import os
import asyncio
from typing import List, Dict, Any, Optional, Union
import PIL.Image
import numpy as np
from PIL import Image
import io
import base64
import time
import openai
from openai import AsyncOpenAI

# Import helper functions from the original gpt module
from .gpt import (
    DEFAULT_GPT_ENGINE,
    DEFAULT_GPT_REASONING_EFFORT,
    encode_image_file,
    encode_numpy_image,
    encode_pil_image,
    num_tokens_from_messages,
)

# Create async client
async_client = AsyncOpenAI()


async def get_chat_completions_async(
    messages,
    n_samples: int = 1,
    temperature: float = 0.1,
    # max_tokens: int = 1024,  # Max tokens for completion only.
    engine: str = DEFAULT_GPT_ENGINE,
    # top_p=1, # better never set both temperature or top_p
    reasoning_effort: str = DEFAULT_GPT_REASONING_EFFORT,
    max_attempts_rate_limit=5,
    rate_limit_seconds=30,
    seed=0,
):
    """Async version of get_chat_completions"""
    pause_for_rate_limit = False
    for idx in range(max_attempts_rate_limit):
        if pause_for_rate_limit:
            print(
                f"ERR: Codex rate limit. On attempt {idx}/{max_attempts_rate_limit} after waiting {rate_limit_seconds}s."
            )
            await asyncio.sleep(rate_limit_seconds)
            rate_limit_seconds *= 2  # Exponential backoff
        try:
            if (
                # engine == "gpt-3.5-turbo"
                # or engine == "gpt-3.5-turbo-1106"
                # or engine == "gpt-3.5-turbo-16k"
                # or engine == "gpt-4-32k"
                # or engine == "gpt-4"
                # or engine == "gpt-4-1106-preview"
                # or engine == "gpt-4-turbo"
                engine == "gpt-4o"
                or engine == "gpt-4.1"
                # or engine == "gpt-4.1-mini"
                # or engine == "o4-mini"
                or engine == "o3"
                or engine == "gpt-5"
                or engine == "gpt-5-mini"
                or engine == "gpt-5-nano"
                or engine == "gpt-5.1"
                or engine == "gpt-5.2"
                or engine == "gpt-5.4"
                or engine == "gpt-5.4-mini"
                or engine == "gpt-5.4-nano"
                or engine == "gpt-5.5"
                or engine == "gpt-5.6"
                or engine == "gpt-5.6-sol"
                or "ft:" in engine
            ):
                if type(messages) != list:
                    messages = [{"role": "user", "content": messages}]
                # if engine == "gpt-5" or engine == "gpt-5-mini" or engine == "gpt-5-nano" or engine == "gpt-5.1" or engine == "gpt-5.2" or engine == "gpt-5.4":
                if engine in ["gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.5", "gpt-5.6", "gpt-5.6-sol"]:
                    response = await async_client.chat.completions.create(
                        model=engine,
                        messages=messages,
                        reasoning_effort=reasoning_effort,
                        # temperature=temperature,
                        n=n_samples,
                        seed=seed,
                    )
                else:
                    response = await async_client.chat.completions.create(
                        model=engine,
                        messages=messages,
                        temperature=temperature,
                        n=n_samples,
                        seed=seed,
                    )

                n_in_token = response.usage.prompt_tokens
                n_out_token = response.usage.completion_tokens
                prompt_token_details = getattr(response.usage, "prompt_tokens_details", None)
                n_cached_input_token = (
                    getattr(prompt_token_details, "cached_tokens", 0) or 0
                )
                fingerprint = response.system_fingerprint
                if engine == "gpt-5" or engine == "gpt-5.1":
                    in_cost = n_in_token * 1.25  / 1_000_000
                    out_cost = n_out_token * 10.00 / 1_000_000
                elif engine == "gpt-5-nano":
                    in_cost = n_in_token * 0.05  / 1_000_000
                    out_cost = n_out_token * 0.40 / 1_000_000
                elif engine == "gpt-5-mini":
                    in_cost = n_in_token * 0.25  / 1_000_000
                    out_cost = n_out_token * 2.00 / 1_000_000
                elif engine == "gpt-5.2":
                    in_cost = n_in_token * 1.75  / 1_000_000
                    out_cost = n_out_token * 14.00 / 1_000_000
                elif engine == "gpt-5.4":
                    in_cost = n_in_token * 2.50  / 1_000_000
                    out_cost = n_out_token * 15.00 / 1_000_000
                elif engine == "gpt-5.4-mini":
                    in_cost = n_in_token * 0.75  / 1_000_000
                    out_cost = n_out_token * 4.50 / 1_000_000
                elif engine == "gpt-5.4-nano":
                    in_cost = n_in_token * 0.20  / 1_000_000
                    out_cost = n_out_token * 1.25 / 1_000_000
                elif engine == "gpt-5.5":
                    in_cost = n_in_token * 5.00  / 1_000_000
                    out_cost = n_out_token * 30.00 / 1_000_000
                elif engine in {"gpt-5.6", "gpt-5.6-sol"}:
                    if n_in_token > 272_000:
                        input_price = 10.00
                        cached_input_price = 1.00
                        output_price = 45.00
                    else:
                        input_price = 5.00
                        cached_input_price = 0.50
                        output_price = 30.00
                    n_uncached_input_token = n_in_token - n_cached_input_token
                    in_cost = (
                        n_uncached_input_token * input_price
                        + n_cached_input_token * cached_input_price
                    ) / 1_000_000
                    out_cost = n_out_token * output_price / 1_000_000
                elif engine == "gpt-4o":
                    in_cost = n_in_token * 2.50  / 1_000_000
                    out_cost = n_out_token * 10.00 / 1_000_000
                elif engine == "gpt-4.1":
                    in_cost = n_in_token * 2 / 1_000_000
                    out_cost = n_out_token * 8 / 1_000_000
                elif engine == "o3":
                    in_cost = n_in_token * 2  / 1_000_000
                    out_cost = n_out_token * 8 / 1_000_000
                else:
                    raise ValueError(f"Engine {engine} not supported for cost calculation.")
                print(f"Using model engine {engine}, reasoning effort {reasoning_effort}, num in, cached in, out tokens: {n_in_token}, {n_cached_input_token}, {n_out_token}; costs: ${in_cost}, ${out_cost}, total: ${in_cost + out_cost}")
                print(f"system fingerprint: {fingerprint}")

                return [c.message.content for c in response.choices]
            else:
                raise ValueError(f"Engine {engine} not supported.")

        except openai.RateLimitError as e:
            print(e)
            pause_for_rate_limit = True
        except Exception as e:
            print(e)

    return None


async def multimodal_query_async(text_prompt, images, system_prompt=None, dry_run=False, detail_level="auto", **kwargs):
    """
    Async version of multimodal_query
    :param text_prompt: The text prompt
    :param images: a list of images. They can be image path, pil image, or numpy image
    :param system_prompt: Optional system prompt
    :param dry_run: If True, return the prompt without making API call
    :param detail_level: Image detail level ("auto", "low", "high")
    :return: List of completions
    """
    assert detail_level in ["auto", "low", "high"]

    images_base64 = []
    for image in images:
        if isinstance(image, str):
            images_base64.append(encode_image_file(image))
        elif isinstance(image, PIL.Image.Image):
            images_base64.append(encode_pil_image(image))
        elif isinstance(image, np.ndarray):
            images_base64.append(encode_numpy_image(image))
        else:
            raise ValueError("Invalid image format")

    prompt = []
    if system_prompt:
        prompt.append({"role": "system", "content": system_prompt})
    prompt.append({"role": "user", "content": [{"type": "text", "text": text_prompt}]})
    for image_base64 in images_base64:
        prompt[-1]["content"].append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}", "detail": detail_level}})
    if dry_run:
        return prompt

    completions = await get_chat_completions_async(prompt, **kwargs)
    return completions


async def multimodal_query_parallel(
    prompts_and_images: List[Dict[str, Any]],
    system_prompt: Optional[str] = None,
    detail_level: str = "auto",
    **kwargs
) -> List[Union[List[str], None]]:
    """
    Execute multiple multimodal queries in parallel
    
    :param prompts_and_images: List of dicts, each containing:
        - 'text_prompt': The text prompt
        - 'images': List of images (can be image path, PIL image, or numpy array)
    :param system_prompt: Optional system prompt for all queries
    :param detail_level: Image detail level ("auto", "low", "high")
    :param kwargs: Additional arguments passed to get_chat_completions_async
    :return: List of completion results (each result is a list of strings or None)
    
    Example:
        queries = [
            {'text_prompt': 'What is this?', 'images': [image1]},
            {'text_prompt': 'Describe this', 'images': [image2]}
        ]
        results = await multimodal_query_parallel(queries)
    """
    tasks = []
    for item in prompts_and_images:
        task = multimodal_query_async(
            text_prompt=item['text_prompt'],
            images=item['images'],
            system_prompt=system_prompt,
            detail_level=detail_level,
            **kwargs
        )
        tasks.append(task)
    
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Handle exceptions in results
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            print(f"Error in query {i}: {result}")
            processed_results.append(None)
        else:
            processed_results.append(result)
    
    return processed_results


def multimodal_query_parallel_sync(
    prompts_and_images: List[Dict[str, Any]],
    system_prompt: Optional[str] = None,
    detail_level: str = "auto",
    **kwargs
) -> List[Union[List[str], None]]:
    """
    Synchronous wrapper for multimodal_query_parallel
    
    This function can be called from synchronous code and will handle
    the async event loop creation/management.
    
    :param prompts_and_images: List of dicts, each containing:
        - 'text_prompt': The text prompt
        - 'images': List of images (can be image path, PIL image, or numpy array)
    :param system_prompt: Optional system prompt for all queries
    :param detail_level: Image detail level ("auto", "low", "high")
    :param kwargs: Additional arguments passed to get_chat_completions_async
    :return: List of completion results (each result is a list of strings or None)
    
    Example:
        queries = [
            {'text_prompt': 'What is this?', 'images': [image1]},
            {'text_prompt': 'Describe this', 'images': [image2]}
        ]
        results = multimodal_query_parallel_sync(queries)
    """
    # Check if there's already an event loop running
    try:
        loop = asyncio.get_running_loop()
        # If we're here, there's already a loop running, which shouldn't happen in sync code
        # Create a new event loop in a thread
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(
                asyncio.run,
                multimodal_query_parallel(
                    prompts_and_images,
                    system_prompt,
                    detail_level,
                    **kwargs
                )
            )
            return future.result()
    except RuntimeError:
        # No event loop running, we can use asyncio.run directly
        return asyncio.run(
            multimodal_query_parallel(
                prompts_and_images,
                system_prompt,
                detail_level,
                **kwargs
            )
        )


if __name__ == "__main__":
    async def test_parallel_queries():
        queries = [
            {
                'text_prompt': 'Tell me a short joke.',
                'images': []
            },
            {
                'text_prompt': 'What is 2+2?',
                'images': []
            },
            {
                'text_prompt': 'Name a color.',
                'images': []
            }
        ]
        
        print("Testing parallel queries...")
        start_time = time.time()
        results = await multimodal_query_parallel(queries)
        end_time = time.time()
        
        print(f"\nCompleted {len(queries)} queries in {end_time - start_time:.2f} seconds")
        for i, result in enumerate(results):
            print(f"\nQuery {i}: {queries[i]['text_prompt']}")
            print(f"Response: {result[0] if result else 'Error'}")
    
    asyncio.run(test_parallel_queries())
