import os
import openai
import openai.error as err
import time
import tiktoken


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


def get_response_from_chatgpt(prompt, model="gpt-4", temperature=1):
    response = openai.ChatCompletion.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        n=1,
        stop=None,
        temperature=temperature,
    )

    message = response.choices[0].message.content
    return message


def generate_household_objects(rooms):
    strings = []
    for room in rooms:
        objects = get_response_from_chatgpt(
            f"""
                                        Imagine you are living in a household. 
                                        Provide the top 20 most commonly used objects
                                        In the {room}. Use "-" for bullet points a new line
                                        for each object. 
                                        Think step by step
                                        """
        )

        strings.append(objects)

    objects = []
    for string in strings:
        objects += string.replace("- ", "").replace("\"", "").lower().split("\n")

    objects_cleaned = [_object.replace("\\\\n", "") for _object in objects]

    return objects_cleaned


def fast_word_count(string):
    return len(string.split())


def get_completions(
    prompt,
    n_samples: int = 1,
    temperature: float = 0.1,
    max_tokens: int = 1024,  # Max tokens for completion only.
    engine: str = "gpt-4",  # Add gpt-3.5-turbo-16k, gpt-4-32k, etc
    top_p=1,
    max_attempts_rate_limit=5,
    rate_limit_seconds=30,
    seed=None,
):
    pause_for_rate_limit = False
    completion = None
    for idx in range(max_attempts_rate_limit):
        if pause_for_rate_limit:
            print(
                f"ERR: Codex rate limit. On attempt {idx}/{max_attempts_rate_limit} after waiting {rate_limit_seconds}s."
            )
            time.sleep(rate_limit_seconds)
            rate_limit_seconds *= 2  # Exponential backoff
        try:
            if (
                engine == "gpt-3.5-turbo"
                or engine == "gpt-3.5-turbo-1106"
                or engine == "gpt-3.5-turbo-16k"
                or engine == "gpt-4-32k"
                or engine == "gpt-4"
                or engine == "gpt-4-1106-preview"
                or engine == "gpt-4-0125-preview"
                or engine == "gpt-4-turbo"
            ):
                if type(prompt) != list:
                    prompt = [{"role": "user", "content": prompt}]
                completion = openai.ChatCompletion.create(
                    model=engine,
                    messages=prompt,
                    temperature=temperature if top_p is None else 1.0,
                    top_p=top_p if temperature is None else 1.0,
                    n=n_samples,
                    seed=seed,
                )

                n_in_token = completion["usage"]["prompt_tokens"]
                n_out_token = completion["usage"]["completion_tokens"]
                fingerprint = completion["system_fingerprint"]
                in_cost = n_in_token * 0.01 / 1000
                out_cost = n_out_token * 0.03 / 1000
                print(f"num in, out tokens: {n_in_token}, {n_out_token}; costs: ${in_cost}, ${out_cost}, total: ${in_cost + out_cost}")
                print(f"system fingerprint: {fingerprint}")

                return [c["message"]["content"] for c in completion["choices"]]
            else:
                raise ValueError(f"Engine {engine} not supported.")

        except err.InvalidRequestError as e:
            print(e)
            return e
        except err.RateLimitError as e:
            print(e)
            pause_for_rate_limit = True
            completion = e
        except err.APIConnectionError as e:
            print(e)
            pause_for_rate_limit = True
            completion = e
        except err.APIError as e:
            print(e)
            pause_for_rate_limit = True
            completion = e
        except err.ServiceUnavailableError as e:
            print(e)
            pause_for_rate_limit = True
            completion = e
        except err.Timeout as e:
            print(e)
            pause_for_rate_limit = True
            completion = e