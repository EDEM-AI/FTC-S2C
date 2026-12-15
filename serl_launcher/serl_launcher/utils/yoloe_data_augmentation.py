import cv2
import numpy as np

DEFAULT_GRIPPER_POLYGON_REFERENCE_SIZE = (128, 128)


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
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        if x2 <= x1 or y2 <= y1:
            continue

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


def make_black_chroma_key_mask(image, ignore_mask=None):
    """Return a soft mask for black low-saturation regions in an RGB uint8 image."""
    img = image.astype(np.float32) / 255.0
    max_rgb = img.max(axis=2)
    min_rgb = img.min(axis=2)
    chroma = max_rgb - min_rgb
    saturation = chroma / np.maximum(max_rgb, 1e-6)
    luma = img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114

    mask = (luma > 0.010) & (luma < 0.34) & (saturation < 0.50)
    if mask.mean() < 0.02:
        mask = (luma > 0.008) & (luma < 0.42) & (saturation < 0.58)

    if ignore_mask is not None:
        mask = mask & ~(ignore_mask > 0)

    mask = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)
    mask = np.clip((mask - 0.18) / 0.62, 0.0, 1.0)
    if ignore_mask is not None:
        mask = mask * (ignore_mask <= 0).astype(np.float32)
    return mask


def shade_rgb(color, factor):
    return tuple(
        int(x) for x in np.clip(np.asarray(color, dtype=np.float32) * factor, 0, 255)
    )


def draw_random_solids(layer, rng):
    """Draw cube/cuboid/cylinder/irregular colored objects on an RGB layer."""
    height, width = layer.shape[:2]
    palette = np.array(
        [
            [185, 48, 42],
            [42, 95, 170],
            [214, 168, 54],
            [62, 130, 78],
            [150, 92, 155],
            [210, 210, 198],
            [80, 78, 72],
            [168, 120, 72],
            [228, 92, 112],
            [64, 180, 178],
            [104, 84, 210],
            [235, 126, 48],
            [118, 190, 70],
            [54, 196, 232],
            [230, 120, 188],
            [118, 118, 128],
            [236, 226, 112],
            [92, 58, 42],
        ],
        dtype=np.float32,
    )

    for _ in range(int(rng.integers(10, 18))):
        color = tuple(
            int(x)
            for x in np.clip(
                palette[int(rng.integers(0, len(palette)))] + rng.normal(0, 14, 3),
                0,
                255,
            )
        )
        shadow = (0, 0, 0)
        object_type = int(rng.integers(0, 4))
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(0, height))
        obj_w = int(rng.integers(max(14, width // 24), max(24, width // 6)))
        obj_h = int(rng.integers(max(10, height // 30), max(18, height // 8)))
        depth = int(
            rng.integers(max(5, min(obj_w, obj_h) // 5), max(8, min(obj_w, obj_h) // 2))
        )
        x1, y1 = cx - obj_w // 2, cy - obj_h // 2
        x2, y2 = cx + obj_w // 2, cy + obj_h // 2
        dx, dy = int(rng.integers(3, 10)), int(rng.integers(3, 10))

        if object_type in (0, 1):
            box_depth = depth if object_type == 0 else max(4, depth // 2)
            cv2.rectangle(
                layer,
                (x1 + dx, y1 + dy + box_depth),
                (x2 + dx, y2 + dy + box_depth),
                shadow,
                -1,
            )
            front = (x1, y1 + box_depth, x2, y2 + box_depth)
            top = np.array(
                [
                    (x1, y1 + box_depth),
                    (x1 + box_depth, y1),
                    (x2 + box_depth, y1),
                    (x2, y1 + box_depth),
                ],
                dtype=np.int32,
            )
            side = np.array(
                [
                    (x2, y1 + box_depth),
                    (x2 + box_depth, y1),
                    (x2 + box_depth, y2),
                    (x2, y2 + box_depth),
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(layer, [top], shade_rgb(color, 1.18))
            cv2.rectangle(layer, front[:2], front[2:], color, -1)
            cv2.fillPoly(layer, [side], shade_rgb(color, 0.70))
        elif object_type == 2:
            cv2.ellipse(
                layer,
                ((x1 + x2) // 2 + dx, (y1 + y2) // 2 + dy),
                (max(3, obj_w // 2), max(3, obj_h // 2)),
                0,
                0,
                360,
                shadow,
                -1,
            )
            top_h = max(4, obj_h // 4)
            cv2.rectangle(
                layer,
                (x1, y1 + top_h // 2),
                (x2, y2 - top_h // 2),
                shade_rgb(color, 0.88),
                -1,
            )
            cv2.ellipse(
                layer,
                ((x1 + x2) // 2, y1 + top_h // 2),
                (max(3, obj_w // 2), max(2, top_h // 2)),
                0,
                0,
                360,
                shade_rgb(color, 1.18),
                -1,
            )
            cv2.ellipse(
                layer,
                ((x1 + x2) // 2, y2 - top_h // 2),
                (max(3, obj_w // 2), max(2, top_h // 2)),
                0,
                0,
                360,
                shade_rgb(color, 0.70),
                -1,
            )
        else:
            points = np.array(
                [
                    (
                        int(cx + rng.normal(0, obj_w * 0.42)),
                        int(cy + rng.normal(0, obj_h * 0.42)),
                    )
                    for _ in range(int(rng.integers(5, 9)))
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(layer, [points + np.array([dx, dy], dtype=np.int32)], shadow)
            cv2.fillPoly(layer, [points], color)
            cv2.polylines(layer, [points[:3]], False, shade_rgb(color, 1.20), 2)


def make_random_black_key_texture(height, width, rng):
    """Create random tablecloth texture with colored 3D-like objects."""
    palettes = {
        "dark": np.array(
            [[18, 18, 18], [38, 36, 34], [58, 54, 48], [35, 45, 55]], dtype=np.float32
        ),
        "gray_cloth": np.array(
            [[62, 62, 60], [92, 88, 78], [124, 118, 96], [82, 102, 92]],
            dtype=np.float32,
        ),
        "paper": np.array(
            [[170, 162, 140], [210, 198, 166], [226, 222, 205], [145, 160, 168]],
            dtype=np.float32,
        ),
        "warm": np.array(
            [[132, 72, 54], [178, 98, 62], [205, 135, 72], [188, 116, 96]],
            dtype=np.float32,
        ),
        "orange": np.array(
            [[180, 88, 38], [218, 126, 54], [238, 164, 72], [154, 74, 48]],
            dtype=np.float32,
        ),
        "yellow": np.array(
            [[188, 158, 56], [222, 190, 82], [238, 216, 132], [150, 134, 62]],
            dtype=np.float32,
        ),
        "green": np.array(
            [[44, 112, 72], [62, 148, 92], [98, 174, 116], [38, 92, 78]],
            dtype=np.float32,
        ),
        "teal": np.array(
            [[38, 118, 116], [42, 154, 150], [72, 184, 172], [28, 92, 106]],
            dtype=np.float32,
        ),
        "cyan": np.array(
            [[54, 132, 170], [82, 174, 206], [126, 204, 224], [38, 100, 142]],
            dtype=np.float32,
        ),
        "blue": np.array(
            [[42, 82, 150], [58, 106, 190], [96, 138, 218], [34, 62, 112]],
            dtype=np.float32,
        ),
        "purple": np.array(
            [[96, 64, 146], [132, 82, 178], [164, 118, 206], [74, 54, 118]],
            dtype=np.float32,
        ),
        "pink": np.array(
            [[170, 76, 112], [210, 104, 142], [232, 142, 170], [132, 62, 104]],
            dtype=np.float32,
        ),
        "red": np.array(
            [[148, 48, 46], [190, 62, 58], [222, 96, 82], [118, 42, 50]],
            dtype=np.float32,
        ),
        "pastel": np.array(
            [[178, 206, 196], [220, 184, 202], [224, 214, 156], [176, 194, 224]],
            dtype=np.float32,
        ),
        "industrial": np.array(
            [[84, 94, 104], [118, 128, 132], [142, 126, 104], [74, 82, 76]],
            dtype=np.float32,
        ),
        "wood": np.array(
            [[116, 72, 44], [154, 92, 52], [188, 124, 68], [94, 58, 42]],
            dtype=np.float32,
        ),
        "metal": np.array(
            [[118, 124, 130], [152, 158, 164], [188, 194, 198], [92, 100, 108]],
            dtype=np.float32,
        ),
        "high_contrast": np.array(
            [[28, 36, 42], [222, 214, 184], [192, 64, 56], [48, 118, 184]],
            dtype=np.float32,
        ),
    }
    tone_names = list(palettes.keys())
    tone_name = tone_names[int(rng.integers(0, len(tone_names)))]
    main_tone = palettes[tone_name][int(rng.integers(0, len(palettes[tone_name])))]
    main_tone = np.clip(main_tone + rng.normal(0, 8, 3), 0, 255).astype(np.float32)

    y_grad = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    x_grad = np.linspace(0, 1, width, dtype=np.float32)[None, :, None]
    corners = np.clip(main_tone[None, :] + rng.normal(0, 28, (4, 3)), 0, 255).astype(
        np.float32
    )
    texture = (
        corners[0][None, None, :] * (1 - x_grad) * (1 - y_grad)
        + corners[1][None, None, :] * x_grad * (1 - y_grad)
        + corners[2][None, None, :] * (1 - x_grad) * y_grad
        + corners[3][None, None, :] * x_grad * y_grad
    )

    yy = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    wave = np.zeros((height, width, 1), dtype=np.float32)
    for _ in range(4):
        wave += np.sin(
            (xx * rng.uniform(3.0, 16.0) + yy * rng.uniform(3.0, 16.0)) * np.pi * 2
            + rng.uniform(0, np.pi * 2)
        )[..., None]
    wave = (wave - wave.min()) / max(float(wave.max() - wave.min()), 1e-6)
    texture += (wave - 0.5) * rng.uniform(14.0, 32.0)

    for scale, alpha in ((5, 0.10), (12, 0.16), (32, 0.16)):
        small_h = max(2, height // scale)
        small_w = max(2, width // scale)
        noise = main_tone[None, None, :] + rng.normal(0, 18, (small_h, small_w, 1))
        noise = np.clip(noise + rng.normal(0, 2, (small_h, small_w, 3)), 0, 255).astype(
            np.uint8
        )
        noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
        texture = texture * (1 - alpha) + noise.astype(np.float32) * alpha

    texture = np.clip(texture, 0, 255).astype(np.uint8)
    solids = texture.copy()
    draw_random_solids(solids, rng)
    texture = cv2.addWeighted(texture, 0.72, solids, 0.28, 0)
    return cv2.GaussianBlur(texture, (3, 3), 0)


def augment_black_chroma_key_texture(
    image,
    ignore_mask=None,
    seed=None,
):
    """Replace black chroma-keyed pixels with random texture and colored solids."""
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    key_mask = make_black_chroma_key_mask(image, ignore_mask=ignore_mask)
    if not np.any(key_mask > 0.01):
        return image

    texture = make_random_black_key_texture(height, width, rng).astype(np.float32)
    alpha = key_mask[..., None]
    composed = image.astype(np.float32) * (1.0 - alpha) + texture * alpha
    return np.clip(composed, 0, 255).astype(np.uint8)


def augment_yoloe_black_chroma_key_texture(
    image,
    model,
    prompt_names,
    ignore_mask=None,
    seed=None,
    conf=0.01,
    iou=0.99,
    max_det=5,
):
    """Use YOLOE only to preserve foreground, then texture black chroma-keyed pixels.

    This does not replace the whole non-foreground background. Random texture is
    applied only where the original image is keyed as
    black, while YOLOE foreground and ignore_mask regions are preserved.
    """
    if ignore_mask is None:
        ignore_mask = np.zeros(image.shape[:2], dtype=np.uint8)

    yolo_input = mask_out_polygon_region(image, ignore_mask, fill_value=0)
    results = model.predict(
        yolo_input,
        conf=conf,
        iou=iou,
        max_det=max_det,
        verbose=False,
    )
    if not results or results[0].masks is None or len(results[0].boxes) == 0:
        return image

    _, _, foreground_mask = extract_prompt_segments(results[0], prompt_names)
    if not np.any(foreground_mask > 0):
        return image

    preserve_mask = np.maximum(foreground_mask, ignore_mask)
    return augment_black_chroma_key_texture(
        image,
        ignore_mask=preserve_mask,
        seed=seed,
    )


def make_scaled_polygon_mask(
    image_shape,
    polygon_points,
    reference_size=None,
):
    """Create a closed polygon mask from ordered points.

    If reference_size is provided, points are scaled from that reference resolution
    into the current image resolution. Otherwise, points are treated as direct pixel
    coordinates in the current image.
    """
    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon = np.asarray(polygon_points, dtype=np.float32)
    if polygon.ndim != 2 or polygon.shape[1] != 2:
        raise ValueError("polygon_points must be an array-like of shape [N, 2].")

    if reference_size is not None:
        ref_width, ref_height = reference_size

        if ref_width <= 0 or ref_height <= 0:
            raise ValueError("reference_size must be positive.")

        scale_x = width / float(ref_width)
        scale_y = height / float(ref_height)
        scaled_polygon = polygon.copy()
        scaled_polygon[:, 0] *= scale_x
        scaled_polygon[:, 1] *= scale_y
    else:
        scaled_polygon = polygon.copy()

    scaled_polygon = np.round(scaled_polygon).astype(np.int32)
    scaled_polygon[:, 0] = np.clip(scaled_polygon[:, 0], 0, width - 1)
    scaled_polygon[:, 1] = np.clip(scaled_polygon[:, 1], 0, height - 1)

    cv2.fillPoly(mask, [scaled_polygon], 255)
    return mask


def mask_out_polygon_region(image, polygon_mask, fill_value=0):
    """Return a copy of image with the polygon region replaced by fill_value."""
    masked = image.copy()
    masked[polygon_mask > 0] = fill_value
    return masked
