import json
import logging
import os
import time
from datetime import datetime
from typing import Dict, List

import google.generativeai as genai
from google.generativeai.types import file_types
from src.foundation_models.gemini import get_response_with_videos
from src.foundation_models.model_types import GoogleModelType
from src.foundation_models.parsing import (
    convert_dictionaries_frames_to_mm_ss,
    parse_code_block,
)
from src.foundation_models.prompts.object_parsing import object_of_interest_prompt
from termcolor import cprint

prompt_dir = os.path.join(os.path.dirname(__file__), "../prompts/")


# create a logger to a tmp dir
tmp_dir = os.path.join(os.path.dirname(__file__), f".tmp/{datetime.now().strftime('%Y%m%d_%H%M%S')}_obj_parsing")
os.makedirs(tmp_dir, exist_ok=True)
formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

file_handler = logging.FileHandler(os.path.join(tmp_dir, f"{__name__}.log"))
file_handler.setFormatter(formatter)
file_handler.setLevel(logging.DEBUG)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(file_handler)


def parse_object_of_interest(
    segments: Dict,
    segment_id: int,
    gemini_model_type: GoogleModelType = GoogleModelType.G_2_5_PRO_THINK,
    task_name: str = "unknown_task",
    video_files: List[file_types.File] = [],
    derived_fps: int = 20,
):
    """_summary_

    Args:
        segments (Dict[str, List[Dict]]): _description_
        gemini_model_type (GoogleModelType, optional): _description_. Defaults to GoogleModelType.G_2_5_PRO_THINK.
        task_name (str, optional): _description_. Defaults to "unknown_task".
        video_files (List[Union[str, file_types.File]], optional): _description_. Defaults to [].
    """

    model = genai.GenerativeModel(gemini_model_type)

    for segment in segments.values():
        convert_dictionaries_frames_to_mm_ss(segment, derived_fps)

    logger.debug("Temporal segments: %s", json.dumps(segments, indent=2))

    video_prompts = []
    for segment in segments.values():
        assert type(segment) == list, f"Expected list, got {type(segment)}"
        video_prompts.append(
            f"""The one temporal segment of this demonstration is the following:
            \n{json.dumps(segment[segment_id], indent=2)}"""
        )

    main_prompt = object_of_interest_prompt.format(task_name=task_name)

    start_time = time.time()
    # get the response from the model
    response = get_response_with_videos(model, video_files, video_prompts, main_prompt)
    end_time = time.time()

    logger.debug("Response: %s", response)
    logger.debug("Main prompt: %s", main_prompt)
    logger.debug("Time taken: %s", end_time - start_time)

    try:
        json_response = parse_code_block(response)
        json_response = json_response.replace("json", "")
        if json_response is None:
            import pdb; pdb.set_trace()
    except Exception as e:
        print(f"Couldn't find json code block: {e}")
        logger.debug("Response: %s", response)
        raise e

    try:
        response_dicts = json.loads(json_response)
    except Exception as e:
        print(f"Failed to parse json response: {e}")
        logger.debug("Response: %s", json_response)
        raise e

    print(f"Time taken: {end_time - start_time}")
    cprint("Done", "green")

    return response_dicts
