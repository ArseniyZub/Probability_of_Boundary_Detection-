import argparse
import cv2 as cv
from matplotlib import pyplot as plt
import numpy as np
from scipy.io import loadmat

from scr.preprocessing import load_image, smooth_image
from scr.feature_maps import color_map, brightness_map, texton_map
from scr.gradient_computation import pb_detection
from scr.base_maps import sobelDetector, cannyDetector

# image = pre.load_image("./data/input/250087.jpg")
# number = 5096
# number = 22013
# number = 61086
number = 8143
image = load_image(f"./data/images/train/{number}.jpg")
original = image.copy()
# mat = loadmat(f"./data/ground_truth/test/{number}.mat")

height, width = image.shape[0], image.shape[1]

mat = loadmat(
    f"./data/ground_truth/train/{number}.mat",
    squeeze_me=True,
    struct_as_record=False
)

gt = np.zeros((height, width), dtype=bool)
for person in mat["groundTruth"]:
    gt |= person.Boundaries.astype(bool)


image = smooth_image(image)
cv.imwrite("./data/tempResults/smooth_image.jpg", image)

color = color_map(image).reshape(image.shape[:2])
bright = brightness_map(image).reshape(image.shape[:2])
texton = texton_map(image).reshape(image.shape[:2])

plt.imsave("./data/tempResults/color.jpg", color, cmap='tab10')
plt.imsave("./data/tempResults/bright.jpg", bright, cmap='tab10')
plt.imsave("./data/tempResults/texton.jpg", texton, cmap='tab10')


sobel = sobelDetector(image)
canny = cannyDetector(image)

t_sobel = sobelDetector(image).reshape(image.shape[:2])
t_canny = cannyDetector(image).reshape(image.shape[:2])

plt.imsave("./data/tempResults/sobel.jpg", t_sobel, cmap="gray")
plt.imsave("./data/tempResults/canny.jpg", t_canny, cmap="gray")


n_bright = 16
n_color = 16
n_texton = 64
scale = [5]

parse_variables = argparse.ArgumentParser()

parse_variables.add_argument("--input", 
                            type=str, 
                            default=f"./data/images/train/{number}.jpg", 
                            )
parse_variables.add_argument("--output",
                            type=str, 
                            default="./data/tempResults/sobel.jpg")
parse_variables.add_argument("--n_bright", type=int, default=16)
parse_variables.add_argument("--n_color", type=int, default=16)
parse_variables.add_argument("--n_texton", type=int, default=64)
parse_variables.add_argument("--scale", type=int, default=5)


pb, (Tg, Bg, Cg) = pb_detection(
    texton, bright, color, sobel, canny, (height, width), n_bright, n_color, n_texton, scale)
pb_show = np.clip(pb/np.percentile(pb[pb > 0], 99), 0, 1)
plt.imsave("./data/tempResults/pb_result.jpg", pb_show, cmap="gray")

fig, ax = plt.subplots(1, 4, figsize=(16, 5))
for a, img, title in zip(ax, [ Bg, Cg, Tg, pb_show], ["Bg", "Cg", "Tg", "Pb"]):
    a.imshow(img, cmap="gray")
    a.set_title(title)
    a.axis("off")
plt.show()


folder = "./data/tempResults"
cv.imwrite(f"{folder}/{number}_original.png", original)

plt.imsave(f"{folder}/{number}_sobel.png",
           t_sobel, cmap="gray", vmin=0, vmax=1)

plt.imsave(f"{folder}/{number}_canny.png",
           t_canny, cmap="gray", vmin=0, vmax=1)

plt.imsave(f"{folder}/{number}_pb.png",
           pb_show, cmap="gray", vmin=0, vmax=1)

plt.imsave(f"{folder}/{number}_gt.png",
           gt, cmap="gray", vmin=0, vmax=1)

fig, ax = plt.subplots(1, 5, figsize=(20, 6))

images = [
    cv.cvtColor(original, cv.COLOR_BGR2RGB),
    t_sobel,
    t_canny,
    pb_show,
    gt
]

titles = [
    "Original",
    "Sobel",
    "Canny",
    "Pb",
    "Ground Truth"
]

for a, img, title in zip(ax, images, titles):
    a.imshow(img, cmap="gray", vmin=0, vmax=1)
    a.set_title(title)
    a.axis("off")

plt.tight_layout()
plt.show()












# print(type(output_lines))
# print(output_lines.shape)
# print(output_lines.dtype)
# print(np.unique(output_lines))
# plt.imshow(mean_features, cmap="gray", vmin=0, vmax=1)
# plt.imshow(output_lines, cmap="gray", vmin=0, vmax=1)


# plt.axis("off")
# plt.show()


# radiuses = [3, 6, 9, 15]

# fig, axes = plt.subplots(2, 4, figsize=(12, 6))

# for k in range(8):
#     axes.flat[k].imshow(
#         gradient_color[:, :, k, 0],
#         cmap="gray"
#     )
#     axes.flat[k].set_title(f"θ = {k * 22.5}°")
#     axes.flat[k].axis("off")

# plt.tight_layout()
# plt.show()

# ----------------------------------------------------
# Feature_maps
# brightness = fea.brightness_map(image)
# plt.imshow(brightness, cmap="tab20")
# plt.title("brightness")
# plt.colorbar()
# plt.axis("off")
# plt.show()

# print(type(brightness))
# print(brightness.shape)
# print(brightness.dtype)
# print(np.unique(brightness))

# ----------------------------------------------------
# color = fea.color_map(image)
# plt.imshow(color, cmap="tab20")
# plt.title("color")
# plt.colorbar()
# plt.axis("off")
# plt.show()

# ----------------------------------------------------
# texton_map = fea.texton_map(image)
# print(type(texton_map))
# print(texton_map.shape)
# print(texton_map.dtype)
# print(np.unique(texton_map))
# plt.imshow(texton_map, cmap="tab20")
# plt.title("texton")
# plt.colorbar()
# plt.axis("off")
# plt.show()


# ----------------------------------------------------
# print(create_disk(3))
# M1, M2 = half_disks(3, 90)
# print(M1)
# print(M2)

# mask = half_disks(3, np.pi / 2)
# texton_map = fea.texton_map(image).reshape(image.shape[:2])
# h1, h2 = get_histogram(texton_map, mask, 100, 200)

# h1 = h1.flatten()
# h2 = h2.flatten()
# print(h1)
# print(h1.size)
# print(type(h1))


# chi_square1 = chi_square(h1, h2)
# print(chi_square1)


# ----------------------------------------------------
# fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# brightness = fea.brightness_map(image).reshape(image.shape[:2])
# im1 = axes[0].imshow(brightness, cmap="tab20")
# axes[0].set_title("Brightness")
# axes[0].axis("off")
# fig.colorbar(im1, ax=axes[0])

# color = fea.color_map(image).reshape(image.shape[:2])
# im2 = axes[1].imshow(color, cmap="tab20")
# axes[1].set_title("Color")
# axes[1].axis("off")
# fig.colorbar(im2, ax=axes[1])

# texton_map = fea.texton_map(image).reshape(image.shape[:2])
# im3 = axes[2].imshow(texton_map, cmap="tab20")
# axes[2].set_title("Texton")
# axes[2].axis("off")
# fig.colorbar(im3, ax=axes[2])

# plt.tight_layout()
# plt.show()



# print("\n")
# gray_image = convert_to_gray(image)
# res = sobelDetector(gray_image)
# print(res)
# print(type(res))
# print(res.shape)
# print(res.dtype)
# print(np.unique(res))

