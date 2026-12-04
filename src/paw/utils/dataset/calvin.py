import numpy as np
import os


def load_images(path, indices, type="rgb_static"):
    """ Given the directory path and a list of indices
    load the images from disk

    Args:
        path (str): _description_
        indices (list[int]): _description_

    Returns:
        _type_: _description_
    """
    images = []
    for idx in indices:
        t = np.load(f"{path}/episode_{idx:07d}.npz", allow_pickle=True)
        images.append(t[type])
    return np.array(images)


def copy_over_episodes(path: str, indices: list[str], new_directory: str):
    """copy over episodes of npz files from the original
    directory to the a new subdirectory

    Args:
        path (str): _description_
        indices (list[str]): _description_
        new_directory (str): _description_
    """
    for idx in indices:
        os.system(f"cp {path}/episode_{idx:07d}.npz {os.path.join(new_directory, f'episode_{idx:07d}.npz')}")
