import numpy as np
import cv2 as cv
from sklearn.cluster import KMeans
from matplotlib import pyplot as plt

from scipy.ndimage import gaussian_filter

def gabor_kernel(lambd, theta, psi, sigma, gamma, test=False):
    sigmaX = sigma
    sigmaY = float(sigma)/gamma

    std_deviation = 3
    xMax = max(abs(std_deviation*sigmaX*np.cos(theta)), 
               abs(std_deviation*sigmaY*np.sin(theta)))
    xMax = np.ceil(max(1, xMax))

    yMax = max(abs(std_deviation*sigmaX*np.sin(theta)), 
               abs(std_deviation*sigmaY*np.cos(theta)))
    yMax = np.ceil(max(1, yMax))

    (x, y) = np.meshgrid(np.arange(-xMax, xMax + 1), np.arange(-yMax, yMax + 1))

    x_changed = x*np.cos(theta) + y*np.sin(theta)
    y_changed = -x*np.sin(theta) + y*np.cos(theta)

    # сменил знак на - перед psi, для случая π/2(нечетная составляющая)
    kernel = np.exp(
        -(x_changed**2 + gamma**2*y_changed**2)/(2*sigma**2)) * np.cos((2*np.pi*x_changed)/lambd - psi)

    if test == False:
        kernel -= kernel.mean()
        kernel /= np.abs(kernel).sum()
        return kernel
    else:
        return kernel, (x, y)


def gabor_filter_bank(image):
    # gamma < 1 делает ядро вытянутым вдоль полос.
    thetas = np.arange(0, np.pi, np.pi/8)
    psi = 0
    sigmas = [2, 4, 6]
    gamma = 0.5

    gabor_features = []

    for sigma in sigmas:
        lambd = 2.0*sigma
        for theta in thetas:
            even = gabor_kernel(lambd, theta, psi, sigma, gamma)
            odd = gabor_kernel(lambd, theta, np.pi/2, sigma, gamma)

            dist_even = cv.filter2D(image, cv.CV_64F, even, borderType=cv.BORDER_REFLECT)
            dist_odd = cv.filter2D(image, cv.CV_64F, odd, borderType=cv.BORDER_REFLECT)
            # берём энергию квадратурной пары — признак не зависит от фазы, 
            # т.е. от того, где именно внутри полосы стоит пиксель.

            gabor_features.append(np.sqrt(dist_even**2 + dist_odd**2).ravel())

    return np.array(gabor_features).T


def gaussian_kernel(sigma, test=False):
    std_deviation = 3
    radius = int(np.ceil(std_deviation*sigma))

    (x, y) = np.meshgrid(np.arange(-radius, radius + 1), 
                         np.arange(-radius, radius + 1))
    kernel = np.exp(-(x**2 + y**2)/(2*sigma**2))

    if test == False:
        return kernel/kernel.sum()
    else:
        return kernel, (x, y)


def dog_filter_bank(image):
    sigmas = [1, 2, 4, 8]
    dogs_features = []
    for i in range(len(sigmas) - 1):
        blur1 = cv.filter2D(image, cv.CV_64F, gaussian_kernel(sigmas[i]))
        blur2 = cv.filter2D(image, cv.CV_64F, gaussian_kernel(sigmas[i + 1]))

        dog = blur2 - blur1
        dogs_features.append(dog)

    return np.array([dog.flatten() for dog in dogs_features]).T



