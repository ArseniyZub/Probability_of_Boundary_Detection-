import cv2 as cv
import numpy as np
from sklearn.cluster import KMeans
from scipy.ndimage import gaussian_filter

from scr.preprocessing import convert_to_gray, convert_to_lab
from scr.filters import *

def brightness_map(image) -> np.ndarray:
    gray_image = convert_to_gray(image)
    gray_image = gray_image.reshape(-1, 1).astype(np.float64)

    brightness_array = KMeans(n_clusters=16, n_init=10, random_state=0).fit_predict(gray_image)

    return brightness_array

    
def color_map(image) -> np.ndarray:
    lab_image = convert_to_lab(image)
    lab_image = lab_image.reshape(-1, 3).astype(np.float64)
    temp = lab_image[:, 1:] 
    
    color_array = KMeans(n_clusters=16, n_init=10, random_state=0).fit_predict(temp)

    return color_array


def standardize(features):
    mean = features.mean(axis=0)
    std = features.std(axis=0)

    for i in range(len(std)):
        if std[i] == 0:
            std[i] = 1

    return (features - mean)/std


def texton_map(image) -> np.ndarray:
    gray_image = convert_to_gray(image).astype(np.float64)

    gabor_filter = gabor_filter_bank(gray_image)
    dog_filter = dog_filter_bank(gray_image)

    gabor = standardize(gabor_filter)/np.sqrt(gabor_filter.shape[1])
    dog = standardize(dog_filter)/np.sqrt(dog_filter.shape[1])
    features = np.hstack((gabor, dog))

    array = KMeans(n_clusters=64, n_init=10, random_state=0).fit_predict(features)

    return array