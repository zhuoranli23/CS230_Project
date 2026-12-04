from enum import Enum


class GoogleModelType(str, Enum):
    G_1_5_PRO_LATEST = "gemini-1.5-pro-latest"
    G_1_5_FLASH = "gemini-1.5-flash"
    G_2_0_FLASH = "gemini-2.0-flash"
    G_2_0_PRO = "gemini-2.0-pro-exp-02-05"
    G_2_5_PRO_THINK = "gemini-2.5-pro-preview-03-25"
    G_2_5_FLASH = "gemini-2.5-flash-preview-04-17"
