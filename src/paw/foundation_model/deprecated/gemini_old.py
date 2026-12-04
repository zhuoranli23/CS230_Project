from typing import List, Union

import google.generativeai as genai
import numpy as np
from google.generativeai.types import file_types
from google.generativeai.types.generation_types import GenerationConfig
from PIL import Image

def get_response_with_images(model: genai.GenerativeModel, prompt: str, images: np.ndarray):
    """Generate response with image and prompt

    Args:
        model (genai.GenerativeModel): _description_
        prompt (str): _description_
        images (np.array): _description_

    Returns:
        _type_: _description_
    """

    images = [Image.fromarray(image) for image in images]
    response = model.generate_content([*images, prompt])
    return response.text


def get_response_with_video(
    model: genai.GenerativeModel,
    prompt: str,
    video_file_name: Union[str, file_types.File],
    timeout: int = 180,
    temperature: float = 0.0,
):
    """Generate response with video and text prompt

    Args:
        model (genai.GenerativeModel): _description_
        prompt (str): _description_
        video_file_name (str): _description_
        timeout (int, optional): _description_. Defaults to 120.

    Returns:
        _type_: _description_
    """

    if isinstance(video_file_name, str):
        print("Uploading file...")
        video_file = genai.upload_file(path=video_file_name)
    else:
        video_file = video_file_name
    print(f"Gemini video file url: {video_file.uri}")

    # Check whether the file is ready to be used.
    while video_file.state.name == "PROCESSING":
        video_file = genai.get_file(video_file.name)

    if video_file.state.name == "FAILED":
        raise ValueError(video_file.state.name)

    config = GenerationConfig(temperature=temperature)
    response = model.generate_content(
        [video_file, prompt], generation_config=config, request_options={"timeout": timeout}
    )
    return response.text


def get_response_with_videos(
    model: genai.GenerativeModel,
    video_files: List[file_types.File],
    video_prompts: List[str],
    main_prompt: str,
    timeout: int = 180,
    temperature: float = 0.0,
):
    """Generate response with video and text prompt

    Args:
        model (genai.GenerativeModel): _description_
        prompt (str): _description_
        video_file_name (str): _description_
        timeout (int, optional): _description_. Defaults to 120.

    Returns:
        _type_: _description_
    """
    config = GenerationConfig(temperature=temperature)

    content_prompt = []
    for video, prompt in zip(video_files, video_prompts):
        content_prompt.append(video)
        content_prompt.append(prompt)
    content_prompt.append(main_prompt)

    response = model.generate_content(
        content_prompt,
        generation_config=config,
        request_options={"timeout": timeout}
    )
    return response.text


def get_response_with_text(
    model: genai.GenerativeModel,
    prompt: str,
    timeout: int = 3,
    temperature: float = 0.0
) -> str:
    """Generate response with text-only prompt

    Args:
        model (genai.GenerativeModel): _description_
        prompt (str): _description_
        timeout (int, optional): _description_. Defaults to 3.
        temperature (float, optional): _description_. Defaults to 0.0.

    Returns:
        str: _description_
    """

    config = GenerationConfig(temperature=temperature)
    response = model.generate_content(
        [prompt], generation_config=config, request_options={"timeout": timeout}
    )
    return response.text
