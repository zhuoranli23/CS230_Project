import numpy as np
import cv2
import supervision as sv


MIN_AREA_PERCENTAGE = 0.005
MAX_AREA_PERCENTAGE = 0.20


def generate_som_image_prompt(image: np.ndarray, sam_result):
    """_summary_

    Args:
        image (np.ndarray): _description_
        sam_result (_type_): _description_

    Returns:
        np.ndarray: _description_
    """
    
    detections = sv.Detections.from_sam(sam_result=sam_result)

    # filter masks
    height, width, _ = image.shape
    image_area = height * width

    min_area_mask = (detections.area / image_area) > MIN_AREA_PERCENTAGE
    max_area_mask = (detections.area / image_area) < MAX_AREA_PERCENTAGE
    detections = detections[min_area_mask & max_area_mask]

    # setup annotators
    mask_annotator = sv.MaskAnnotator(
        color_lookup=sv.ColorLookup.INDEX,
        opacity=0.1
    )
    label_annotator = sv.LabelAnnotator(
        color_lookup=sv.ColorLookup.INDEX,
        text_position=sv.Position.CENTER,
        text_scale=0.5,
        text_color=sv.Color.WHITE,
        color=sv.Color.BLACK,
        text_thickness=1
    )

    # annotate
    labels = [str(i) for i in range(len(detections))]

    annotated_image = mask_annotator.annotate(
        scene=image.copy(), detections=detections)
    annotated_image = label_annotator.annotate(
        scene=annotated_image, detections=detections, labels=labels)

    return annotated_image, detections
