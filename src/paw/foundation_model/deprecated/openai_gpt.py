import openai
import time
import tiktoken
import base64
import numpy as np
from PIL import Image
import io
import re

from openai import OpenAI


def encode_image_file(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def encode_numpy_image(image):
    # check if image is a numpy array
    assert isinstance(image, np.ndarray)
    pil_image = Image.fromarray(image.astype("uint8"))
    return encode_pil_image(pil_image)


def encode_pil_image(pil_image):
    # Convert the PIL Image to a bytes object
    img_byte_arr = io.BytesIO()
    pil_image.save(img_byte_arr, format="PNG")
    img_byte_arr = img_byte_arr.getvalue()

    # Encode bytes to Base64 string
    base64_string = base64.b64encode(img_byte_arr).decode("utf-8")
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


def query_vlm(prompt: str, image: np.ndarray, engine="gpt-4o") -> str:
    """
    Query the VLM model with a prompt and an image.
    :param prompt:
    :param image:
    :return:
    """

    base64_image = encode_numpy_image(image)
    prompt_dict = [
        {"role": "user", "content": prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                }
            ],
        },
    ]
    completions = get_chat_completions(prompt_dict, engine=engine)
    assert len(completions) == 1
    completion = completions[0]
    return completion


def get_chat_completions(
    messages,
    n_samples: int = 1,
    temperature: float = 0.1,
    engine: str = "gpt-4",  # Add gpt-3.5-turbo-16k, gpt-4-32k, etc
    top_p=1,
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
                engine == "gpt-4-32k"
                or engine == "gpt-4"
                or engine == "gpt-4-1106-preview"
                or engine == "gpt-4-turbo"
                or engine == "gpt-4o"
            ):
                if type(messages) != list:
                    messages = [{"role": "user", "content": messages}]
                response = client.chat.completions.create(
                    model=engine,
                    messages=messages,
                    temperature=temperature if top_p is None else 1.0,
                    top_p=top_p if temperature is None else 1.0,
                    n=n_samples,
                    seed=seed,
                )

                n_in_token = response.usage.prompt_tokens
                n_out_token = response.usage.completion_tokens
                fingerprint = response.system_fingerprint
                in_cost = n_in_token * 0.01 / 1000
                out_cost = n_out_token * 0.03 / 1000
                #                 print(
                #                     f"""
                # ====================== Chat Completion ======================
                # | num in, out tokens: {n_in_token}, {n_out_token}
                # | costs: ${in_cost}, ${out_cost}, total: ${np.round(in_cost + out_cost, 6)}
                # | system fingerprint: {fingerprint}
                # =============================================================
                # """
                #                 )

                return [c.message.content for c in response.choices]
            else:
                raise ValueError(f"Engine {engine} not supported.")

        except openai.RateLimitError as e:
            print(e)
            pause_for_rate_limit = True
        except Exception as e:
            print(e)

    return None


def extract_python_program(input_text):
    pattern = r"```python\n(.*?)```"
    matches = re.findall(pattern, input_text, flags=re.DOTALL)
    return matches


def extract_description_program(input_text):
    pattern = r"\*\*\*(.*?)\*\*\*"
    matches = re.findall(pattern, input_text, flags=re.DOTALL)
    return matches


def extract_json(input_text):
    pattern = r"```json(.*?)```"
    matches = re.findall(pattern, input_text, flags=re.DOTALL)
    return matches


def extract_code(input_text):
    pattern = r"`(.*?)`"
    matches = re.findall(pattern, input_text, flags=re.DOTALL)
    return matches
