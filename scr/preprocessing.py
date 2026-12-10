import mimetypes
import os
import cv2 as cv
import numpy as np
from pathlib import Path

def load_image(path):
    path_t = Path(path)

    if path_t.suffix.lower() not in [".jpg", ".png", ".bmp"]:
        print("Неподдерживаемый формат")


    image = cv.imread(path)
    return image

def convert_to_gray(image) -> np.ndarray:
    gray_image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    return gray_image

def convert_to_lab(image) -> np.ndarray:
    lab_image = cv.cvtColor(image, cv.COLOR_BGR2LAB)

    return lab_image

def smooth_image(image) -> np.ndarray:
    smooth_image = cv.bilateralFilter(image, 7, 20, 20)
    
    return smooth_image