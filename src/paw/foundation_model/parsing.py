import re
from typing import Dict, List, Optional
import json


def second_to_mm_ss(seconds):
    minutes = int(seconds // 60)
    seconds = int(seconds % 60)
    return f"{minutes:02}:{seconds:02}"


def convert_mm_ss_string_to_seconds(string):
    minutes, seconds = string.split(":")
    return int(minutes) * 60 + int(seconds)


def parse_code_block(string) -> Optional[str]:

    # find all the code blocks
    code_blocks = re.findall(r"```(.*?)```", string, re.DOTALL)

    # return the code blocks
    return code_blocks[-1] if code_blocks else None

def parse_json(input_string):
    if "json" in input_string:
        input_string = input_string.replace("json", "")
    json_response = parse_code_block(input_string)
    json_dict = json.loads(json_response)
    return json_dict


def parse_code_blocks(string) -> Optional[str]:

    # find all the code blocks
    code_blocks = re.findall(r"```(.*?)```", string, re.DOTALL)

    # return the code blocks
    return code_blocks if code_blocks else None

def parse_jsons(input_string):
    if "json" in input_string:
        input_string = input_string.replace("json", "")
    json_response = parse_code_blocks(input_string)
    json_dicts = [json.loads(json_response) for json_response in json_response]
    return json_dicts


def convert_dictionaries_mm_ss_to_seconds(dicts: List[Dict], fps):
    for dictionary in dicts:
        for key in dictionary.keys():
            if re.match(r"^\d{2}:\d{2}$", str(dictionary[key])):
                dictionary[key] = convert_mm_ss_string_to_seconds(dictionary[key]) * fps
    return dicts


def convert_dictionaries_frames_to_mm_ss(dicts: List[Dict], fps):
    for dictionary in dicts:
        for key in dictionary.keys():
            if re.match(r"^\d{1,4}$", str(dictionary[key])):
                dictionary[key] = second_to_mm_ss(dictionary[key] / fps)
    return dicts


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