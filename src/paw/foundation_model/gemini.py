import json
import os
import time
import threading
import tempfile

from google import genai
from google.genai import types

from typing import List, Dict, Optional, Union, Tuple, Any

import paw.utils.env

gemini_api_key = os.environ["GEMINI_API_KEY"]
client = genai.Client(api_key=gemini_api_key)

_GEMINI_MAPPING_LOCK = threading.Lock()


def _load_mapping_locked(video_id_mapping_json: str) -> dict:
    """Load mapping inside lock, tolerant to missing/empty/corrupted files."""
    if not os.path.exists(video_id_mapping_json):
        return {}
    try:
        with open(video_id_mapping_json, "r") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return {}


def _atomic_write_json(path: str, data: dict):
    """Atomically write JSON to avoid partial writes under concurrency."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(path) + ".tmp.", dir=directory)
    try:
        with os.fdopen(fd, "w") as tmp_file:
            json.dump(data, tmp_file)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

def upload_video_to_gemini(video_path: str, video_id_mapping_json: str):

    # Load mapping under lock and check for existing entry
    with _GEMINI_MAPPING_LOCK:
        video_id_mapping = _load_mapping_locked(video_id_mapping_json)
        video_id_name = video_id_mapping.get(video_path)

    print(f"video_id_mapping_json: {video_id_mapping_json}")
    print(f"video_path: {video_path}")

    if video_id_name:
        try:
            video_id = client.files.get(name=video_id_name)
            print(f"Video already exists in Gemini: {video_id_name}")
            return video_id
        except Exception as exc:
            error_text = str(exc)
            stale_mapping = any(
                marker in error_text
                for marker in (
                    "PERMISSION_DENIED",
                    "NOT_FOUND",
                    "may not exist",
                    "does not exist",
                )
            )
            if not stale_mapping:
                raise
            print(
                f"Cached Gemini file {video_id_name} is unavailable to the "
                "current API project; re-uploading"
            )
            with _GEMINI_MAPPING_LOCK:
                video_id_mapping = _load_mapping_locked(video_id_mapping_json)
                if video_id_mapping.get(video_path) == video_id_name:
                    del video_id_mapping[video_path]
                    _atomic_write_json(video_id_mapping_json, video_id_mapping)

    # Upload outside lock
    print(f"Uploading video to Gemini: {video_path}")
    video_id = client.files.upload(file=video_path)

    while video_id.state.name == "PROCESSING":
        print(".", end="", flush=True)
        time.sleep(1)
        video_id = client.files.get(name=video_id.name)

    print("\nVideo uploaded successfully!")

    if video_id.state.name == "FAILED":
        raise ValueError(f"Video upload failed: {video_id.state.name}")

    # Persist mapping atomically under lock
    with _GEMINI_MAPPING_LOCK:
        video_id_mapping = _load_mapping_locked(video_id_mapping_json)
        video_id_mapping[video_path] = video_id.name
        _atomic_write_json(video_id_mapping_json, video_id_mapping)

    return video_id


def print_video_id_mapping(video_id_mapping_json: str):
    with _GEMINI_MAPPING_LOCK:
        video_id_mapping = _load_mapping_locked(video_id_mapping_json)
    for video_path, video_id_name in video_id_mapping.items():
        print(f"{video_path}: {video_id_name}")
    if len(video_id_mapping) == 0:
        print("No video id mapping found")


def remove_video_from_gemini(video_id_name, video_id_mapping_json: str):
    """Delete a remote Gemini file and atomically remove its cache mapping.

    The operation is intentionally idempotent: a file that has already expired
    or been deleted still has its stale local mapping removed.
    """
    video_id_name = getattr(video_id_name, "name", video_id_name)
    if not isinstance(video_id_name, str) or not video_id_name:
        raise ValueError("video_id_name must be a non-empty Gemini file name")

    try:
        client.files.delete(name=video_id_name)
    except Exception as exc:
        error_text = str(exc)
        already_absent = any(
            marker in error_text
            for marker in (
                "NOT_FOUND",
                "may not exist",
                "does not exist",
            )
        )
        if not already_absent:
            raise

    with _GEMINI_MAPPING_LOCK:
        video_id_mapping = _load_mapping_locked(video_id_mapping_json)
        video_id_mapping = {
            path: cached_name
            for path, cached_name in video_id_mapping.items()
            if cached_name != video_id_name
        }
        _atomic_write_json(video_id_mapping_json, video_id_mapping)


def list_all_files_in_gemini():
    files = client.files.list()
    print(f"Found {len(files)} files in Gemini")
    for file in files:
        print(file)


def query_gemini(video_id, prompt: str, model="gemini-2.0-flash", verbose: bool = False, temperature: float = 0.0, thinking_budget: int = 0):

    if "3" not in model:
        print(f"Querying Gemini with model: {model}")
        response = client.models.generate_content(
            model=model,
            contents=[video_id, prompt],
            config=types.GenerateContentConfig(
                temperature=temperature,
                thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
                media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH
            )
        )
    else:
        print(f"Querying Gemini with model: {model}")
        if "pro" in model:
            response = client.models.generate_content(
                model=model,
                contents=[video_id, prompt],
                config=types.GenerateContentConfig(
                    # temperature=temperature, # use default temperature 1.0 for Gemini 3.0
                    thinking_config=types.ThinkingConfig(thinking_level="low"),
                    media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH
                )
            )
        else:
            assert "flash" in model, "Model must be either gemini-3-pro-preview or gemini-3.5-flash"
            response = client.models.generate_content(
                model=model,
                contents=[video_id, prompt],
                config=types.GenerateContentConfig(
                    # temperature=temperature, # use default temperature 1.0 for Gemini 3.0
                    thinking_config=types.ThinkingConfig(thinking_level="minimal"),
                    # thinking_config=types.ThinkingConfig(thinking_level="low"),
                    media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH
                )
            )

    if verbose:
        print(response.text)
    
    return response


