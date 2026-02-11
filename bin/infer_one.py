import logging
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from torchvision import transforms

import patchcore.common
import patchcore.patchcore
import patchcore.utils

LOGGER = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ----------------------------
# Configure here (no CLI args)
# ----------------------------
MODEL_PATH = "results/project/group_7/models/mvtec_myclass"
IMAGE_PATH = "/home/featurize/work/patchcore-inspection-main/frame_000000_1770694176583145774.jpg"
GPU_ID = 0
# Tuples are (height, width). 640x480 means width=640, height=480.
INPUT_HEIGHT = 480
INPUT_WIDTH = 640
RESIZE = (INPUT_HEIGHT, INPUT_WIDTH)
IMAGESIZE = (INPUT_HEIGHT, INPUT_WIDTH)
FAISS_ON_GPU = True
FAISS_NUM_WORKERS = 4

# Optional outputs (set to None to disable)
MASK_OUT = "/home/featurize/work/patchcore-inspection-main/frame_000133_heatmap.png"
BOX_OUT = "/home/featurize/work/patchcore-inspection-main/frame_000133_box.png"

# Timing
WARMUP_RUNS = 0
MEASURE_RUNS = 1
LOG_STAGE_TIMES = True

# Box behavior
BOX_THRESH = 0.85
BOX_COLOR = "red"
BOX_WIDTH = 3
MIN_BOX_AREA_RATIO = 0.005
MAX_BOXES = 3
SCORE_THRESH = 5.0

def main():
    logging.basicConfig(level=logging.INFO)

    use_cuda = GPU_ID is not None and torch.cuda.is_available()
    
    if GPU_ID is not None and not torch.cuda.is_available():
        LOGGER.warning("CUDA is not available. Falling back to CPU.")
    
    device = patchcore.utils.set_torch_device([GPU_ID] if use_cuda else [])
    faiss_on_gpu = FAISS_ON_GPU and use_cuda

    if FAISS_ON_GPU and not use_cuda:
        LOGGER.warning("FAISS GPU search disabled because CUDA is unavailable.")
    nn_method = patchcore.common.FaissNN(faiss_on_gpu, FAISS_NUM_WORKERS)

    patchcore_instance = patchcore.patchcore.PatchCore(device)
    t0 = time.perf_counter()
    patchcore_instance.load_from_path(
        load_path=MODEL_PATH, device=device, nn_method=nn_method
    )
    t1 = time.perf_counter()
    LOGGER.info("Model load time: %.3f s", t1 - t0)

    transform = transforms.Compose(
        [
            transforms.Resize(RESIZE),
            transforms.CenterCrop(IMAGESIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    image = Image.open(IMAGE_PATH).convert("RGB")
    image_t = transform(image).unsqueeze(0)

    if LOG_STAGE_TIMES:
        LOGGER.info("Starting warmup runs: %d", WARMUP_RUNS)
    for _ in range(WARMUP_RUNS):
        _ = patchcore_instance.predict(image_t)

    if use_cuda:
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    if LOG_STAGE_TIMES:
        LOGGER.info("Starting measured runs: %d", MEASURE_RUNS)
    for _ in range(MEASURE_RUNS):
        scores, masks = patchcore_instance.predict(image_t)
    if use_cuda:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    if MEASURE_RUNS > 0:
        LOGGER.info(
            "Inference time per frame: %.3f ms (avg over %d runs)",
            (t1 - t0) * 1000.0 / MEASURE_RUNS,
            MEASURE_RUNS,
        )
    score = float(scores[0])
    LOGGER.info("Anomaly score: %.6f", score)

    mask = masks[0]
    if isinstance(mask, np.ndarray):
        mask_arr = mask
    else:
        mask_arr = np.array(mask)
    mask_norm = mask_arr - mask_arr.min()
    denom = mask_norm.max() - mask_norm.min()
    if denom > 0:
        mask_norm = mask_norm / denom

    if MASK_OUT:
        # Normalize to 0-255 for visualization.
        mask_img = (mask_norm * 255).astype(np.uint8)
        mask_img_pil = Image.fromarray(mask_img).resize(
            image.size, resample=Image.BILINEAR
        )
        mask_img_pil.save(MASK_OUT)
        LOGGER.info("Saved mask to: %s", MASK_OUT)

    if BOX_OUT:
        if SCORE_THRESH is not None and score < SCORE_THRESH:
            LOGGER.info(
                "Score %.6f is below score_thresh %.6f. No box will be drawn.",
                score,
                SCORE_THRESH,
            )
            boxed = image.copy()
            boxed.save(BOX_OUT)
            LOGGER.info("Saved boxed image to: %s", BOX_OUT)
            return

        mask_img_full = Image.fromarray((mask_norm * 255).astype(np.uint8)).resize(
            image.size, resample=Image.BILINEAR
        )
        mask_full = np.array(mask_img_full) / 255.0
        binary = mask_full >= BOX_THRESH

        boxed = image.copy()
        draw = ImageDraw.Draw(boxed)
        labeled, num_components = ndimage.label(binary)
        min_pixels = max(1, int(MIN_BOX_AREA_RATIO * binary.size))
        components = []
        for comp_idx in range(1, num_components + 1):
            ys, xs = np.where(labeled == comp_idx)
            area = len(xs)
            if area < min_pixels:
                continue
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            peak = float(mask_full[ys, xs].max())
            components.append((peak, area, x0, y0, x1, y1))

        components.sort(reverse=True)
        if MAX_BOXES > 0:
            components = components[:MAX_BOXES]

        if components:
            for peak, area, x0, y0, x1, y1 in components:
                draw.rectangle([x0, y0, x1, y1], outline=BOX_COLOR, width=BOX_WIDTH)
                LOGGER.info(
                    "BBox: x0=%d y0=%d x1=%d y1=%d area=%d peak=%.3f",
                    x0,
                    y0,
                    x1,
                    y1,
                    area,
                    peak,
                )
        else:
            LOGGER.info(
                "No valid components above threshold=%.3f and min_area_ratio=%.4f.",
                BOX_THRESH,
                MIN_BOX_AREA_RATIO,
            )

        boxed.save(BOX_OUT)
        LOGGER.info("Saved boxed image to: %s", BOX_OUT)


if __name__ == "__main__":
    main()
