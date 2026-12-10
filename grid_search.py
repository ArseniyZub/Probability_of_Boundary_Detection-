import csv
import json
import os
import glob
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np
from scipy.io import loadmat

from scr.preprocessing import load_image, smooth_image
from scr.base_maps import sobelDetector, cannyDetector
from scr.feature_maps import brightness_map, color_map, texton_map
from scr.gradient_computation import texture_gradient, compression_gradient

DATA_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRAIN_FOLDER = f"{DATA_FOLDER}/images/train"
TEST_FOLDER = f"{DATA_FOLDER}/images/test"

TRAIN_GT_FOLDER = f"{DATA_FOLDER}/ground_truth/train"
TEST_GT_FOLDER = f"{DATA_FOLDER}/ground_truth/test"

RESULTS_FOLDER = f"{DATA_FOLDER}/tempResults"
CACHE_FOLDER = f"{RESULTS_FOLDER}/cache"
IMAGES_PER_SPLIT = 50

IMAGE_FOLDER = TRAIN_FOLDER
GT_FOLDER = TRAIN_GT_FOLDER


def get_gt(number, shape, GT_FOLDER):
    mat = loadmat(f"{GT_FOLDER}/{number}.mat", squeeze_me=True, struct_as_record=False)
    persons = mat["groundTruth"]
    gt = np.zeros(shape, dtype=bool)

    for person in persons:
        gt |= person.Boundaries.astype(bool)
    return gt


def get_images(numbers, image_folder=None, gt_folder=None):
    if image_folder is None:
        image_folder = IMAGE_FOLDER
    if gt_folder is None:
        gt_folder = GT_FOLDER

    items = []
    for i, number in enumerate(numbers):
        print(f"{i + 1}/{len(numbers)}: {number}")
        Bg, Cg, Tg, canny, sobel = get_maps(number, image_folder)
        gt = get_gt(number, Bg.shape, gt_folder)

        dist = cv.distanceTransform((~gt).astype(np.uint8), cv.DIST_L2, 3)
        items.append({"Bg": Bg.astype(np.float32), 
                      "Cg": Cg.astype(np.float32),
                      "Tg": Tg.astype(np.float32), 
                      "canny": canny.astype(np.float32),
                      "sobel": sobel.astype(np.float32),
                      "gt": gt, 
                      "near_gt": dist <= 2})
    return items


def get_maps(number, image_folder=None):
    if image_folder is None:
        image_folder = IMAGE_FOLDER

    cache_path = f"{CACHE_FOLDER}/{number}.npz"

    if os.path.exists(cache_path):
        data = np.load(cache_path)
        return (
            data["Bg"],
            data["Cg"],
            data["Tg"],
            data["canny"],
            data["sobel"]
        )

    image = load_image(f"{image_folder}/{number}.jpg")
    image = smooth_image(image)
    h, w = image.shape[:2]

    bright = brightness_map(image).reshape(h, w)
    color = color_map(image).reshape(h, w)
    texton = texton_map(image).reshape(h, w)

    radiuses = [5]
    Bg = compression_gradient(texture_gradient(bright, 16, radiuses))
    Cg = compression_gradient(texture_gradient(color, 16, radiuses))
    Tg = compression_gradient(texture_gradient(texton, 64, radiuses))
    

    canny = cannyDetector(image).reshape(h, w)
    sobel = sobelDetector(image).reshape(h, w)

    cache_path = f"{CACHE_FOLDER}/{number}.npz"
    os.makedirs(CACHE_FOLDER, exist_ok=True)
    np.savez(cache_path,
             Bg=Bg, 
             Cg=Cg, 
             Tg=Tg, 
             canny=canny, 
             sobel=sobel
    )

    return Bg, Cg, Tg, canny, sobel


def get_f(items, w_b, w_c, w_t, w_canny, fixed_threshold=None, return_threshold=False):
    # thresholds = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    # thresholds = [0.001, 0.01, 0.1, 0.15]
    thresholds = np.arange(0.01, 1.0, 0.01)
    if fixed_threshold is not None:
        thresholds = [fixed_threshold]

    n = len(thresholds)

    predict_all = [0]*n
    predict_good = [0]*n
    gt_all = 0
    gt_hit = [0]*n

    kernel = np.ones((5, 5), np.uint8)
    for item in items:
        features = w_b*item["Bg"] + w_c*item["Cg"] + w_t*item["Tg"]
        base = w_canny*item["canny"] + (1 - w_canny)*item["sobel"]

        pb = features*base
        pb = pb/(pb.max() + 1e-12)


        pb_extand = cv.dilate(pb, kernel)

        values = pb[pb > min(thresholds)]
        values_good = pb[item["near_gt"]]
        values_hit = pb_extand[item["gt"]]

        gt_all += item["gt"].sum()
        for i in range(n):
            predict_all[i] += (values > thresholds[i]).sum()
            predict_good[i] += (values_good > thresholds[i]).sum()
            gt_hit[i] += (values_hit > thresholds[i]).sum()

    best_f = 0
    best_precision = 0
    best_recall = 0
    best_threshold = thresholds[0]

    beta = 1

    # for graph
    temp_precision = []
    temp_recall = []

    for i in range(n):
        precision = predict_good[i]/(predict_all[i] + 1e-12)
        recall = gt_hit[i]/(gt_all + 1e-12)
        f = (1 + beta**2)*precision*recall/(beta**2*precision + recall + 1e-12)

        #for graph
        temp_precision.append(precision)
        temp_recall.append(recall)

        if f > best_f:
            best_f = f
            best_precision = precision
            best_recall = recall
            best_threshold = thresholds[i]

        
    # for graph
    res_precision_recall = {
        'precision': precision, 
        'recall': recall, 
        'best_precision': best_precision, 
        'best_recall': best_recall, 
        'best_f': best_f
    }

    if return_threshold:
        return best_f, best_precision, best_recall, best_threshold
    
    return best_f, best_precision, best_recall


def find_weights(items):
    final_set = []
    for brightness in range(11):
        for color in np.arange(11 - brightness):
            texton = 10 - brightness - color
            for w_canny in [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1]:
                final_set.append((brightness/10, color/10, texton/10, w_canny))
        


    with ThreadPoolExecutor() as pool:
        results = list(pool.map(
            lambda w: get_f(items, *w),
            final_set
        ))

    return [
        (f, precision, recall, weights) for 
             weights, (f, precision, recall) in zip(final_set, results)
    ]


def get_best(results, min_weight=0):
    best_f = -1
    best_weights = None
    for f, _, _, weights in results:
        if min(weights[:3]) < min_weight - 1e-12:
            continue
        if f > best_f:
            best_f = f
            best_weights = weights
    return best_weights


def save_results(results):
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    with open(f"{RESULTS_FOLDER}/precision_recall1.csv", "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "precision", "recall", "f",
            "brightness", "color", "texton", "canny"
        ])

        for f, precision, recall, weights in results:
            writer.writerow([precision, recall, f, *weights])
            
def save_best_weights(w_b, w_c, w_t, w_canny, threshold):
    os.makedirs("data/tempResults", exist_ok=True)

    weights = {
        "brightness": float(w_b),
        "color": float(w_c),
        "texton": float(w_t),
        "canny": float(w_canny),
        "sobel": float(1 - w_canny),
        "threshold": float(threshold)
    }

    with open(
        "./best_weights.json", "w", encoding="utf-8"
    ) as file:
        json.dump(weights, file, indent=4)

    print("Оптимальные веса сохранены")
    
def main():
    print("cache folder:", CACHE_FOLDER)
    train_paths = sorted(glob.glob(f"{TRAIN_FOLDER}/*.jpg"))[:IMAGES_PER_SPLIT]
    test_paths = sorted(glob.glob(f"{TEST_FOLDER}/*.jpg"))[:IMAGES_PER_SPLIT]

    for folder, paths in [(TRAIN_FOLDER, train_paths), (TEST_FOLDER, test_paths)]:
        if len(paths) < IMAGES_PER_SPLIT:
            raise ValueError(f"{folder}: expected {IMAGES_PER_SPLIT} images, found {len(paths)}")

    train_numbers = [os.path.basename(path)[:-4] for path in train_paths]
    test_numbers = [os.path.basename(path)[:-4] for path in test_paths]

    train_items = get_images(train_numbers, TRAIN_FOLDER, TRAIN_GT_FOLDER)

    results = find_weights(train_items)
    save_results(results)
 
    min_weight = 0.1
    w_b, w_c, w_t, w_canny = get_best(results, min_weight)


    _, _, _, threshold = get_f(train_items, w_b, w_c, w_t, w_canny, return_threshold=True)
    equal_weights = (1/3, 1/3, 1/3, 0.5)
    _, _, _, init_threshold = get_f(train_items, *equal_weights, return_threshold=True)

    save_best_weights(
        w_b,
        w_c,
        w_t,
        w_canny,
        threshold
    )

    train_f, train_precision, train_recall = get_f(
        train_items,
        w_b, w_c, w_t, w_canny,
        fixed_threshold=threshold
    )

    test_items = get_images(test_numbers, TEST_FOLDER, TEST_GT_FOLDER)
    test_f, test_precision, test_recall = get_f(
        test_items,
        w_b, w_c, w_t, w_canny,
        fixed_threshold=threshold
    )
    init_f, init_precision, init_recall = get_f(
        test_items, *equal_weights, fixed_threshold=init_threshold
    )

    print(f"Train F1: {train_f:.4f}")
    print(f"Test F1:  {test_f:.4f}")
    print(f"Difference: {train_f - test_f:.4f}")

    print(f"\n===== Results (min weight = {min_weight}) =====")
    print(f"brightness = {w_b}")
    print(f"color      = {w_c}")
    print(f"texton     = {w_t}")
    print(f"canny      = {w_canny}")
    print(f"sobel      = {round(1 - w_canny, 2)}")
    print(f"threshold  = {threshold}   (best on fit images)")
    print("\n")
    print(f"new weights:   F={test_f:.4f}  precision={test_precision:.4f}  recall={test_recall:.4f}")
    print(f"equal weights: F={init_f:.4f}  precision={init_precision:.4f}  recall={init_recall:.4f}")


if __name__ == "__main__":
    main()
