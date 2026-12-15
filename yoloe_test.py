from ultralytics import YOLOE
import cv2
import matplotlib.pyplot as plt
import numpy as np

PROMPTS = ["white charger", "black robot arm", "white power strip"]
MODEL_PATH = "/home/dexforce/real-world-rl/yoloe-26x-seg.pt"
IMAGE_PATH = "/home/dexforce/real-world-rl/datasets/usb_insert_data3/success_data/success_data16/419122271420_0017.png"


def extract_prompt_segments(result, prompt_names):
    orig = result.orig_img.copy()
    h, w = orig.shape[:2]
    per_prompt_masked = {prompt: np.zeros_like(orig) for prompt in prompt_names}
    merged_mask = np.zeros((h, w), dtype=np.uint8)

    if result.masks is None or len(result.boxes) == 0:
        return per_prompt_masked, np.zeros_like(orig), merged_mask

    for idx, box in enumerate(result.boxes):
        cls_id = int(box.cls[0].item())
        cls_name = result.names[cls_id]
        if cls_name not in per_prompt_masked:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        mask = (result.masks.data[idx].cpu().numpy() * 255).astype(np.uint8)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        roi_mask = mask[y1:y2, x1:x2]
        roi_img = orig[y1:y2, x1:x2]
        obj = cv2.bitwise_and(roi_img, roi_img, mask=roi_mask)

        current = per_prompt_masked[cls_name][y1:y2, x1:x2]
        per_prompt_masked[cls_name][y1:y2, x1:x2] = np.where(
            roi_mask[..., None] > 0, obj, current
        )
        merged_mask = np.maximum(merged_mask, mask)

    merged = np.zeros_like(orig)
    for prompt in prompt_names:
        merged = np.maximum(merged, per_prompt_masked[prompt])

    return per_prompt_masked, merged, merged_mask


def make_subtle_texture_pattern(height, width, rng):
    overlay = np.zeros((height, width, 3), dtype=np.float32)

    lighting_presets = np.array(
        [
            [1.20, 1.10, 0.75],
            [0.80, 0.90, 1.20],
            [1.20, 0.80, 0.80],
            [0.80, 1.15, 0.80],
            [0.80, 0.85, 1.20],
            [1.10, 0.80, 1.15],
            [1.15, 1.10, 0.80],
            [0.80, 1.10, 1.15],
        ],
        dtype=np.float32,
    )
    base_color = rng.integers(90, 180, size=3).astype(np.float32)
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    x_grad = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]

    preset_a = lighting_presets[int(rng.integers(0, len(lighting_presets)))]
    preset_b = lighting_presets[int(rng.integers(0, len(lighting_presets)))]
    color_a = base_color * preset_a
    color_b = base_color[::-1] * preset_b

    grad_a = color_a[None, None, :] * (1.0 - y_grad) + color_b[None, None, :] * y_grad
    grad_b = color_b[None, None, :] * (1.0 - x_grad) + color_a[None, None, :] * x_grad
    grad_a = np.repeat(grad_a, width, axis=1)
    grad_b = np.repeat(grad_b, height, axis=0)
    overlay = cv2.addWeighted(grad_a, 0.55, grad_b, 0.45, 0)

    stripe_layer = np.zeros_like(overlay)
    for _ in range(int(rng.integers(12, 24))):
        color = (
            base_color * lighting_presets[int(rng.integers(0, len(lighting_presets)))]
        )
        color = tuple(float(x) for x in np.clip(color, 0, 255))
        thickness = int(rng.integers(2, 5))
        if rng.random() < 0.5:
            y = int(rng.integers(0, height))
            cv2.line(stripe_layer, (0, y), (width - 1, y), color, thickness)
        else:
            x = int(rng.integers(0, width))
            cv2.line(stripe_layer, (x, 0), (x, height - 1), color, thickness)

    blob_layer = np.zeros_like(overlay)
    for _ in range(int(rng.integers(8, 16))):
        color = (
            base_color * lighting_presets[int(rng.integers(0, len(lighting_presets)))]
        )
        color = tuple(float(x) for x in np.clip(color, 0, 255))
        center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        axes = (
            int(rng.integers(max(10, width // 14), max(24, width // 6))),
            int(rng.integers(max(10, height // 14), max(24, height // 6))),
        )
        angle = float(rng.integers(0, 180))
        cv2.ellipse(blob_layer, center, axes, angle, 0, 360, color, -1)

    overlay = cv2.addWeighted(overlay, 0.58, stripe_layer, 0.42, 0)
    overlay = cv2.addWeighted(overlay, 0.65, blob_layer, 0.35, 0)
    overlay = cv2.GaussianBlur(overlay, (17, 17), 0)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def make_pattern_texture(height, width, rng):
    pattern = np.zeros((height, width, 3), dtype=np.uint8)

    line_layer = np.zeros_like(pattern)
    for _ in range(int(rng.integers(18, 32))):
        color = tuple(int(x) for x in rng.integers(40, 256, size=3))
        thickness = int(rng.integers(1, 3))
        pt1 = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        pt2 = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        cv2.line(line_layer, pt1, pt2, color, thickness)

    dot_layer = np.zeros_like(pattern)
    for _ in range(int(rng.integers(40, 80))):
        color = tuple(int(x) for x in rng.integers(60, 256, size=3))
        center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        radius = int(rng.integers(1, 4))
        cv2.circle(dot_layer, center, radius, color, -1)

    hatch_layer = np.zeros_like(pattern)
    spacing = int(rng.integers(18, 32))
    offset = int(rng.integers(0, spacing))
    hatch_color = tuple(int(x) for x in rng.integers(80, 220, size=3))
    for x in range(-height, width, spacing):
        cv2.line(
            hatch_layer,
            (x + offset, 0),
            (x + height + offset, height),
            hatch_color,
            1,
        )

    pattern = cv2.addWeighted(pattern, 0.45, line_layer, 0.55, 0)
    pattern = cv2.addWeighted(pattern, 0.7, dot_layer, 0.3, 0)
    pattern = cv2.addWeighted(pattern, 0.75, hatch_layer, 0.25, 0)
    pattern = cv2.GaussianBlur(pattern, (5, 5), 0)
    return pattern


def make_random_background_scene(height, width, rng):
    base = np.full((height, width, 3), rng.integers(80, 150), dtype=np.uint8)
    brightness_gain = rng.uniform(0.90, 1.16, size=(height, width, 1)).astype(
        np.float32
    )
    brightened = np.clip(base.astype(np.float32) * brightness_gain, 0, 255)
    blurred = cv2.GaussianBlur(brightened.astype(np.uint8), (11, 11), 0).astype(
        np.float32
    )

    overlay = make_subtle_texture_pattern(height, width, rng).astype(np.float32)
    pattern = make_pattern_texture(height, width, rng).astype(np.float32)
    alpha_map = rng.uniform(0.18, 0.32, size=(height, width, 1)).astype(np.float32)
    pattern_alpha = rng.uniform(0.06, 0.12, size=(height, width, 1)).astype(np.float32)

    colored = blurred * (1.0 - alpha_map) + overlay * alpha_map
    background = colored * (1.0 - pattern_alpha) + pattern * pattern_alpha
    return np.clip(background, 0, 255).astype(np.uint8)


def augment_background_with_random_scene(foreground, foreground_mask, seed=None):
    rng = np.random.default_rng(seed)
    height, width = foreground.shape[:2]
    random_scene = make_random_background_scene(height, width, rng)
    composed = np.where(foreground_mask[..., None] > 0, foreground, random_scene)
    return random_scene, composed


model = YOLOE(MODEL_PATH)
model.set_classes(PROMPTS)

results = model.predict(IMAGE_PATH, conf=0.01, iou=0.1, max_det=5)
result = results[0]
orig = result.orig_img.copy()
annotated = result.plot(boxes=True, masks=True, labels=True)
_, merged_segments, merged_mask = extract_prompt_segments(result, PROMPTS)
random_scene, augmented_scene = augment_background_with_random_scene(
    merged_segments, merged_mask
)

plt.figure(figsize=(20, 5))
imgs = [orig, annotated, merged_segments, random_scene, augmented_scene]
titles = [
    "Original",
    "Standard Detection",
    "Merged Segments",
    "Random Background Scene",
    "Augmented Scene",
]

for i, (title, img) in enumerate(zip(titles, imgs), start=1):
    plt.subplot(1, 5, i)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title, fontsize=10, fontweight="bold")
    plt.axis("off")

plt.tight_layout()
plt.show()
