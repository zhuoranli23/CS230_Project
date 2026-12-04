import os

import PIL.Image
import numpy
import openai
import time
import tiktoken
import base64
import numpy as np
from PIL import Image
import io
import json

# only for testing
# import paw.utils.env
# print(os.getenv("OPENAI_API_KEY"))

from openai import OpenAI
client = OpenAI()


DEFAULT_GPT_ENGINE = "gpt-5.6-sol"
DEFAULT_GPT_REASONING_EFFORT = "medium"


def encode_image_file(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode('utf-8')


def encode_numpy_image(image):
    # check if image is a numpy array
    assert isinstance(image, np.ndarray)
    pil_image = Image.fromarray(image.astype('uint8'))
    return encode_pil_image(pil_image)


def encode_pil_image(pil_image):
    # Convert the PIL Image to a bytes object
    img_byte_arr = io.BytesIO()
    pil_image.save(img_byte_arr, format='PNG')
    img_byte_arr = img_byte_arr.getvalue()

    # Encode bytes to Base64 string
    base64_string = base64.b64encode(img_byte_arr).decode('utf-8')
    return base64_string


def num_tokens_from_messages(messages, model="gpt-3.5-turbo-0613"):
    """Return the number of tokens used by a list of messages."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        print("Warning: model not found. Using cl100k_base encoding.")
        encoding = tiktoken.get_encoding("cl100k_base")
    if model in {
        "gpt-3.5-turbo-0613",
        "gpt-3.5-turbo-16k-0613",
        "gpt-4-0314",
        "gpt-4-32k-0314",
        "gpt-4-0613",
        "gpt-4-32k-0613",
        }:
        tokens_per_message = 3
        tokens_per_name = 1
    elif model == "gpt-3.5-turbo-0301":
        tokens_per_message = 4  # every message follows <|start|>{role/name}\n{content}<|end|>\n
        tokens_per_name = -1  # if there's a name, the role is omitted
    elif "gpt-3.5-turbo" in model:
        print("Warning: gpt-3.5-turbo may update over time. Returning num tokens assuming gpt-3.5-turbo-0613.")
        return num_tokens_from_messages(messages, model="gpt-3.5-turbo-0613")
    elif "gpt-4" in model:
        print("Warning: gpt-4 may update over time. Returning num tokens assuming gpt-4-0613.")
        return num_tokens_from_messages(messages, model="gpt-4-0613")
    else:
        raise NotImplementedError(
            f"""num_tokens_from_messages() is not implemented for model {model}. See https://github.com/openai/openai-python/blob/main/chatml.md for information on how messages are converted to tokens."""
        )
    num_tokens = 0
    for message in messages:
        num_tokens += tokens_per_message
        for key, value in message.items():
            num_tokens += len(encoding.encode(value))
            if key == "name":
                num_tokens += tokens_per_name
    num_tokens += 3  # every reply is primed with <|start|>assistant<|message|>
    return num_tokens


def get_chat_completions(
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
    pause_for_rate_limit = False
    for idx in range(max_attempts_rate_limit):
        if pause_for_rate_limit:
            print(
                f"ERR: Codex rate limit. On attempt {idx}/{max_attempts_rate_limit} after waiting {rate_limit_seconds}s."
            )
            time.sleep(rate_limit_seconds)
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
                    response = client.chat.completions.create(
                        model=engine,
                        messages=messages,
                        reasoning_effort=reasoning_effort,
                        # temperature=temperature,
                        n=n_samples,
                        seed=seed,
                    )
                else:
                    response = client.chat.completions.create(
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


def multimodal_query(text_prompt, images, system_prompt=None, dry_run=False, detail_level="auto", **kwargs):
    """
    :param prompt:
    :param images: a list of images. They can be image path, pil image, or numpy image
    :return:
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

    completions = get_chat_completions(prompt, **kwargs)
    return completions


def paraphrase_negation(pred):
    """Paraphrase NOT_ predicates using OpenAI Chat API. Returns paraphrased string."""
    if not pred.startswith('NOT_'):
        raise ValueError(f"Predicate {pred} does not start with NOT_")
        return pred
    text = pred.replace('NOT_', '', 1).strip()
    prompt = f"Paraphrase the following statement as a natural negation in one sentence:\n'{text}'"
    response = client.chat.completions.create(
        model=DEFAULT_GPT_ENGINE,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        reasoning_effort=DEFAULT_GPT_REASONING_EFFORT,
    )
    return response.choices[0].message.content.strip().strip('"')


def get_openai_embedding(text, model="text-embedding-3-large"):
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding


def create_jsonl_file(examples: list, jsonl_file):
    with open(jsonl_file, 'w') as f:
        for item in examples:
            f.write(json.dumps(item) + "\n")


def upload_finetuning_file(jsonl_file):
    client.files.create(
    file=open(jsonl_file, "rb"),
    purpose="fine-tune"
    )



if __name__ == "__main__":





    prompt = [{"role": "user", "content": "Tell me a short joke."}]
    completions = get_chat_completions(prompt)
    print(completions)
