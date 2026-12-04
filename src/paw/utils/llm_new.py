# import os
# import openai
# import openai.error as err
# import time
# import tiktoken
#
# from openai import OpenAI
# client = OpenAI()
#
#
# def num_tokens_from_messages(messages, model="gpt-3.5-turbo-0613"):
#     """Return the number of tokens used by a list of messages."""
#     try:
#         encoding = tiktoken.encoding_for_model(model)
#     except KeyError:
#         print("Warning: model not found. Using cl100k_base encoding.")
#         encoding = tiktoken.get_encoding("cl100k_base")
#     if model in {
#         "gpt-3.5-turbo-0613",
#         "gpt-3.5-turbo-16k-0613",
#         "gpt-4-0314",
#         "gpt-4-32k-0314",
#         "gpt-4-0613",
#         "gpt-4-32k-0613",
#         }:
#         tokens_per_message = 3
#         tokens_per_name = 1
#     elif model == "gpt-3.5-turbo-0301":
#         tokens_per_message = 4  # every message follows <|start|>{role/name}\n{content}<|end|>\n
#         tokens_per_name = -1  # if there's a name, the role is omitted
#     elif "gpt-3.5-turbo" in model:
#         print("Warning: gpt-3.5-turbo may update over time. Returning num tokens assuming gpt-3.5-turbo-0613.")
#         return num_tokens_from_messages(messages, model="gpt-3.5-turbo-0613")
#     elif "gpt-4" in model:
#         print("Warning: gpt-4 may update over time. Returning num tokens assuming gpt-4-0613.")
#         return num_tokens_from_messages(messages, model="gpt-4-0613")
#     else:
#         raise NotImplementedError(
#             f"""num_tokens_from_messages() is not implemented for model {model}. See https://github.com/openai/openai-python/blob/main/chatml.md for information on how messages are converted to tokens."""
#         )
#     num_tokens = 0
#     for message in messages:
#         num_tokens += tokens_per_message
#         for key, value in message.items():
#             num_tokens += len(encoding.encode(value))
#             if key == "name":
#                 num_tokens += tokens_per_name
#     num_tokens += 3  # every reply is primed with <|start|>assistant<|message|>
#     return num_tokens
#
#
# def get_chat_completions(
#     messages,
#     n_samples: int = 1,
#     temperature: float = 0.1,
#     max_tokens: int = 1024,  # Max tokens for completion only.
#     engine: str = "gpt-4",  # Add gpt-3.5-turbo-16k, gpt-4-32k, etc
#     top_p=1,
#     max_attempts_rate_limit=5,
#     rate_limit_seconds=30,
# ):
#     if get_chat_completions.SKIP_WORD_COUNT:
#         total_length = num_tokens_from_messages(messages, model=engine)
#         if total_length > 16 * 1000:
#             print(f"Warning:: Total length of prompt is {total_length} which is greater than 16k under fast word count.")
#             print('Entering an ipdb shell. Type c to continue. This warning will only appear once.')
#             print('If you are sure this is the behavior you want, type c to continue and the script will skip this warning in the future.')
#             import ipdb; ipdb.set_trace()
#             get_chat_completions.SKIP_WORD_COUNT = True
#
#     pause_for_rate_limit = False
#     completion = None
#     for idx in range(max_attempts_rate_limit):
#         if pause_for_rate_limit:
#             print(
#                 f"ERR: Codex rate limit. On attempt {idx}/{max_attempts_rate_limit} after waiting {rate_limit_seconds}s."
#             )
#             time.sleep(rate_limit_seconds)
#             rate_limit_seconds *= 2  # Exponential backoff
#         try:
#             if (
#                 engine == "gpt-3.5-turbo"
#                 or engine == "gpt-3.5-turbo-1106"
#                 or engine == "gpt-3.5-turbo-16k"
#                 or engine == "gpt-4-32k"
#                 or engine == "gpt-4"
#                 or engine == "gpt-4-1106-preview"
#             ):
#                 if type(messages) != list:
#                     messages = [{"role": "user", "content": messages}]
#                 completion = openai.chat.completion.create(
#                     model=engine,
#                     messages=messages,
#                     temperature=temperature if top_p is None else 1.0,
#                     top_p=top_p if temperature is None else 1.0,
#                     n=n_samples,
#                 )
#                 return [c["message"]["content"] for c in completion["choices"]]
#             else:
#                 raise ValueError(f"Engine {engine} not supported.")
#
#         except err.InvalidRequestError as e:
#             print(e)
#             return e
#         except err.RateLimitError as e:
#             print(e)
#             pause_for_rate_limit = True
#             completion = e
#         except err.APIConnectionError as e:
#             print(e)
#             pause_for_rate_limit = True
#             completion = e
#         except err.APIError as e:
#             print(e)
#             pause_for_rate_limit = True
#             completion = e
#         except err.ServiceUnavailableError as e:
#             print(e)
#             pause_for_rate_limit = True
#             completion = e
#         except err.Timeout as e:
#             print(e)
#             pause_for_rate_limit = True
#             completion = e