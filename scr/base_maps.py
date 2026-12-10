import cv2 as cv
import numpy as np
from scr.preprocessing import convert_to_gray

def sobelDetector(image) -> np.ndarray:
    gray_image = convert_to_gray(image)
    sobel_x = cv.Sobel(gray_image, cv.CV_64F, 1, 0, ksize=3)
    sobel_y = cv.Sobel(gray_image, cv.CV_64F, 0, 1, ksize=3)

    mag = cv.magnitude(sobel_x, sobel_y) # np.sqrt(sobel_x**2 + sobel_y**2)
    mag = np.clip(mag/np.percentile(mag, 99), 0, 1)
    return mag.astype(np.float32).reshape(-1)


def cannyDetector(image) -> np.ndarray: 
    gray_image = convert_to_gray(image)

    median = np.median(gray_image)
    low = int(max(0, 0.66*median))
    high = int(min(255, 1.33*median))
 
    # canny = cv.Canny(gray_image, low, high)
    # return (canny > 0).astype(np.float64).reshape(-1)

    canny = (cv.Canny(gray_image, low, high) > 0).astype(np.float64)
    canny = np.clip(canny/0.266, 0, 1)         # снова в диапазоне [0;1] 1/(sigma*sqrt(2*π)) sigma = 1.5
    return canny.astype(np.float32).reshape(-1)

    