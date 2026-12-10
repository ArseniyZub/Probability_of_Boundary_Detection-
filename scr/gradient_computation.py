import numpy as np
from numba import njit, prange
import json
from pathlib import Path

from scr.feature_maps import *
from scr.preprocessing import *



def half_disks(theta, radius = 5):
    (X, Y) = np.meshgrid(np.arange(-radius, radius + 1), 
                         np.arange(-radius, radius + 1))
    disk = X**2 + Y**2 <= radius**2

    y_new = -X*np.sin(theta) + Y*np.cos(theta)


    M1 = disk & (y_new > 1e-12)
    M2 = disk & (y_new < -(1e-12))

    return M1, M2

# done
# update - для каждого из 64 текстонов построить бинарную карту и применить к ней half-disk
# input_map - 2D 
@njit(fastmath=True)
def get_histogram(input_map, n_clusters, mask1, mask2, x, y):
    radius = (mask1.shape[0] - 1)//2

    h1 = np.zeros(n_clusters)
    h2 = np.zeros(n_clusters)

    for i in range(mask1.shape[0]):
        for j in range(mask1.shape[0]):
            t = input_map[y - radius + i, x - radius + j]

            if mask1[i, j]:
                h1[t] += 1

            if mask2[i, j]:
                h2[t] += 1

    s1 = h1.sum()
    s2 = h2.sum()

    h1 /= s1 if s1 > 0 else 1
    h2 /= s2 if s2 > 0 else 1

    return h1, h2


@njit(fastmath=True)
def chi_square(h1, h2):
    denom = h1 + h2
    t = denom != 0

    return 0.5*np.sum((h1[t] - h2[t])**2 / denom[t])


@njit(fastmath=True, parallel=True)
def _texture_gradient(padded, height, width, n_clusters, masks1, masks2, radius):
    n_thetas = masks1.shape[0]
    gradient = np.zeros((height, width, n_thetas))

    for y in prange(height):
        for x in range(width):
            for k in range(n_thetas):
                h1, h2 = get_histogram(padded, n_clusters, masks1[k], masks2[k], x + radius, y + radius)
                gradient[y, x, k] = chi_square(h1, h2)

    return gradient


def texture_gradient(input_map, n_clusters, radiuses):
    height, width = input_map.shape
    input_map = np.asarray(input_map)

    thetas = np.arange(0, np.pi, np.pi/8)
    # Test radiuses
     # [1, 2, 5, 8, 12],
    # [2, 5, 10, 20, 30],
    # [5, 10, 20, 40]
    # radiuses = [8, 12, 20]
    # radiuses = [5]
    gradient = np.zeros((height, width, len(thetas), len(radiuses)))

    for r, radius in enumerate(radiuses):
        masks = [half_disks(theta, radius,) for theta in thetas]

        mask1 = np.stack([M[0] for M in masks]) 
        mask2 = np.stack([M[1] for M in masks]) 

        # отражаем края, чтобы считать градиент у границы изображения
        padded = np.pad(input_map, radius, mode="reflect")
        gradient[:, :, :, r] = _texture_gradient(padded, height, width, n_clusters, 
                                                 mask1, mask2, radius)

    return gradient



def compression_gradient(gradient):
    grad = gradient.max(axis=2).mean(axis=2)
    return grad/(grad.max() + 1e-12)


def load_best_weights():
    path = (
        Path(__file__).resolve().parent.parent
        / "./"
        / "best_weights.json"
    )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def pb_detection(texton, bright, color, sobel, canny, shape, n_bright=16, n_color=16, n_textons=64, scale=[5]):
    height, width = shape
    
    Bg = compression_gradient(texture_gradient(bright.reshape(height, width), n_bright, scale))
    Cg = compression_gradient(texture_gradient(color.reshape(height, width), n_color, scale))
    Tg = compression_gradient(texture_gradient(texton.reshape(height, width), n_textons, scale))

    weights = load_best_weights()

    features = (
        weights["texton"] * Tg
        + weights["brightness"] * Bg
        + weights["color"] * Cg
    )

    baseline = (
        weights["canny"] * canny.reshape(height, width)
        + weights["sobel"] * sobel.reshape(height, width)
    )

 
    pb = features*baseline
    pb = pb/(pb.max() + 1e-12)
    return pb, (Tg, Bg, Cg)



