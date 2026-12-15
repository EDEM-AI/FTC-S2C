import argparse
import pickle

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torchvision.transforms.functional as TF
from pathlib import Path

DEFAULT_OUTPUT_DIR = Path(
    "/home/dexforce/real-world-rl/artifacts/foreground_lighting_augmentations"
)
DEFAULT_OFFLINE_INPUT_DIR = Path(
    "/home/dexforce/real-world-rl/datasets/charger_data2/success_data/success_data1"
)
DEFAULT_OFFLINE_OUTPUT_DIR = Path(
    "/home/dexforce/real-world-rl/datasets/charger_data2/success_data/success_data1_augmented"
)
DEFAULT_YOLOE_MODEL_PATH = Path(__file__).resolve().parent / "yoloe-26x-seg.pt"
DEFAULT_BACKGROUND_RANDOMIZATION_RATIO = 1.0
DEFAULT_TRAINING_COLOR_LIGHTING_STRENGTH = 0.45
DEFAULT_COLOR_LIGHTING_CYCLE = ("blue", "yellow", "green", "red")
DEFAULT_SEGMENT_PROMPTS = ["white strip", "white charger", "white power"]
DEFAULT_GRIPPER_POLYGON_POINTS_WRIST_2 = [
    (44, 0),
    (46, 18),
    (56, 28),
    (58, 70),
    (68, 80),
    (84, 62),
    (90, 34),
    (100, 26),
    (107, 0),
]
DEFAULT_GRIPPER_POLYGON_POINTS_WRIST_1 = [
    (41, 0),
    (44, 25),
    (55, 37),
    (48, 45),
    (53, 83),
    (63, 93),
    (81, 75),
    (87, 64),
    (91, 47),
    (103, 38),
    (114, 0),
]
DEFAULT_GRIPPER_POLYGON_POINTS = DEFAULT_GRIPPER_POLYGON_POINTS_WRIST_2
DEFAULT_GRIPPER_POLYGON_POINTS_BY_CAMERA = {
    "323622271906": DEFAULT_GRIPPER_POLYGON_POINTS_WRIST_1,
    "419122271420": DEFAULT_GRIPPER_POLYGON_POINTS_WRIST_2,
}
WRIST_POLYGONS = {
    "wrist_1": DEFAULT_GRIPPER_POLYGON_POINTS_WRIST_1,
    "wrist_2": DEFAULT_GRIPPER_POLYGON_POINTS_WRIST_2,
}
DEFAULT_GRIPPER_POLYGON_REFERENCE_SIZE = (128, 128)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
RESAMPLE_NEAREST = getattr(Image, "Resampling", Image).NEAREST
RESAMPLE_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


def normalize_foreground_mask(mask, image_size):
    """Convert a PIL/numpy/torch mask to a [1, H, W] float tensor in {0, 1}."""
    width, height = image_size

    if mask is None:
        return None

    if isinstance(mask, torch.Tensor):
        mask_tensor = mask.detach().float().cpu()
        if mask_tensor.ndim == 3:
            if mask_tensor.shape[0] == 1:
                mask_tensor = mask_tensor[0]
            else:
                mask_tensor = mask_tensor.any(dim=0).float()
        elif mask_tensor.ndim == 4:
            mask_tensor = mask_tensor[0]
            if mask_tensor.shape[0] == 1:
                mask_tensor = mask_tensor[0]
            else:
                mask_tensor = mask_tensor.any(dim=0).float()
    else:
        if isinstance(mask, Image.Image):
            mask_img = mask.convert("L")
        else:
            mask_arr = np.asarray(mask)
            if mask_arr.ndim == 3:
                mask_arr = np.any(mask_arr > 0, axis=2).astype(np.uint8) * 255
            mask_img = Image.fromarray(mask_arr.astype(np.uint8)).convert("L")

        if mask_img.size != (width, height):
            mask_img = mask_img.resize((width, height), RESAMPLE_NEAREST)
        mask_tensor = TF.to_tensor(mask_img)[0]

    if mask_tensor.shape[-2:] != (height, width):
        mask_tensor = F.interpolate(
            mask_tensor[None, None],
            size=(height, width),
            mode="nearest",
        )[0, 0]

    return (mask_tensor > 0.5).float().unsqueeze(0)


def apply_foreground_only(original_img, augmented_img, foreground_mask=None):
    """Keep background unchanged and paste the augmented pixels only on foreground."""
    if foreground_mask is None:
        return augmented_img

    mask = foreground_mask.to(device=original_img.device, dtype=original_img.dtype)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.shape[-2:] != original_img.shape[-2:]:
        mask = F.interpolate(
            mask[None],
            size=original_img.shape[-2:],
            mode="nearest",
        )[0]
    return original_img * (1.0 - mask) + augmented_img * mask


def mask_to_image_shape(foreground_mask, image_tensor):
    """Move a foreground mask to the same device, dtype, and H/W as an image tensor."""
    mask = foreground_mask.to(device=image_tensor.device, dtype=image_tensor.dtype)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.shape[-2:] != image_tensor.shape[-2:]:
        mask = F.interpolate(mask[None], size=image_tensor.shape[-2:], mode="nearest")[
            0
        ]
    return mask


def make_black_chroma_key_mask(img_tensor, preserve_mask=None):
    """Chroma-key black regions for texture replacement."""
    img = torch.clamp(img_tensor, 0, 1)
    max_rgb = img.max(dim=0, keepdim=True).values
    min_rgb = img.min(dim=0, keepdim=True).values
    chroma = max_rgb - min_rgb
    saturation = chroma / torch.clamp(max_rgb, min=1e-6)
    luma = img[0:1] * 0.299 + img[1:2] * 0.587 + img[2:3] * 0.114

    black_key = (luma > 0.010) & (luma < 0.34) & (saturation < 0.50)
    mask = black_key.to(dtype=img.dtype)

    if mask.mean().item() < 0.02:
        relaxed = (luma > 0.008) & (luma < 0.42) & (saturation < 0.58)
        mask = relaxed.to(dtype=img.dtype)

    if preserve_mask is not None:
        preserve = mask_to_image_shape(preserve_mask, img_tensor)
        mask = mask * (1.0 - preserve)

    mask = F.avg_pool2d(mask[None], kernel_size=5, stride=1, padding=2)[0]
    mask = torch.clamp((mask - 0.18) / 0.62, 0, 1)
    if preserve_mask is not None:
        mask = mask * (1.0 - preserve)
    return torch.clamp(mask, 0, 1)


def extract_masked_foreground(img, foreground_mask, background_value=0.0):
    """Return the image foreground on a constant background."""
    mask = mask_to_image_shape(foreground_mask, img)
    background = torch.full_like(img, float(background_value))
    return background * (1.0 - mask) + img * mask


def extract_masked_background(img, foreground_mask, foreground_value=0.0):
    """Return the real background on a constant foreground."""
    mask = mask_to_image_shape(foreground_mask, img)
    foreground_fill = torch.full_like(img, float(foreground_value))
    return img * (1.0 - mask) + foreground_fill * mask


def save_rgba_foreground(img_tensor, mask_tensor, save_path):
    """Save foreground as RGBA with the segmentation mask as alpha."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = TF.to_pil_image(torch.clamp(img_tensor.detach().cpu(), 0, 1)).convert("RGBA")
    alpha = TF.to_pil_image((mask_tensor.detach().cpu() > 0.5).float()).convert("L")
    rgb.putalpha(alpha)
    rgb.save(save_path)


def make_random_color_texture(image_size, seed=None, return_main_tone=False):
    """Create a random texture with a few background objects."""
    width, height = image_size
    rng = np.random.default_rng(seed)

    texture_palettes = {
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
        "off_white": np.array(
            [[232, 226, 210], [242, 237, 222], [220, 214, 196], [248, 244, 232]],
            dtype=np.float32,
        ),
        "brown": np.array(
            [[82, 52, 34], [112, 72, 46], [142, 94, 58], [168, 118, 76]],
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
    tone_names = list(texture_palettes.keys())
    tone_name = tone_names[int(rng.integers(0, len(tone_names)))]
    main_tone = texture_palettes[tone_name][
        int(rng.integers(0, len(texture_palettes[tone_name])))
    ].copy()
    main_tone = np.clip(main_tone + rng.normal(0.0, 8.0, size=3), 0, 255).astype(
        np.float32
    )

    object_palette = np.array(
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

    def sample_cloth_color(alpha=None, jitter_scale=9.0, contrast=1.0):
        base = main_tone + rng.normal(0.0, jitter_scale, size=3).astype(np.float32)
        base = (base - main_tone) * contrast + main_tone
        color = np.clip(base, 0, 255).astype(np.uint8)
        if alpha is None:
            return tuple(int(x) for x in color)
        return tuple(int(x) for x in color) + (int(alpha),)

    def sample_object_color(alpha=None):
        base = object_palette[int(rng.integers(0, len(object_palette)))].copy()
        color = np.clip(base + rng.normal(0.0, 14.0, size=3), 0, 255).astype(np.uint8)
        if alpha is None:
            return tuple(int(x) for x in color)
        return tuple(int(x) for x in color) + (int(alpha),)

    def shade_color(color, factor, alpha=None):
        rgb = np.asarray(color[:3], dtype=np.float32)
        shaded = np.clip(rgb * factor, 0, 255).astype(np.uint8)
        if alpha is None:
            alpha = color[3] if len(color) == 4 else 255
        return tuple(int(x) for x in shaded) + (int(alpha),)

    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    x_grad = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
    color_a = np.asarray(
        sample_cloth_color(jitter_scale=12.0, contrast=1.2), dtype=np.float32
    )
    color_b = np.asarray(
        sample_cloth_color(jitter_scale=12.0, contrast=1.2), dtype=np.float32
    )
    color_c = np.asarray(
        sample_cloth_color(jitter_scale=12.0, contrast=1.2), dtype=np.float32
    )
    color_d = np.asarray(
        sample_cloth_color(jitter_scale=12.0, contrast=1.2), dtype=np.float32
    )
    texture = (
        color_a[None, None, :] * (1.0 - x_grad) * (1.0 - y_grad)
        + color_b[None, None, :] * x_grad * (1.0 - y_grad)
        + color_c[None, None, :] * (1.0 - x_grad) * y_grad
        + color_d[None, None, :] * x_grad * y_grad
    )

    wave = np.zeros((height, width, 1), dtype=np.float32)
    for _ in range(4):
        freq_x = float(rng.uniform(3.0, 16.0))
        freq_y = float(rng.uniform(3.0, 16.0))
        phase = float(rng.uniform(0.0, np.pi * 2.0))
        wave += np.sin((xx * freq_x + yy * freq_y) * np.pi * 2.0 + phase)[..., None]
    wave = (wave - wave.min()) / max(float(wave.max() - wave.min()), 1e-6)
    weave_shadow = (wave - 0.5) * float(rng.uniform(14.0, 32.0))
    texture = texture + weave_shadow

    for scale, alpha in ((5, 0.10), (12, 0.16), (32, 0.16), (80, 0.10)):
        small_w = max(2, width // scale)
        small_h = max(2, height // scale)
        noise = main_tone[None, None, :] + rng.normal(
            0.0, 18.0, size=(small_h, small_w, 1)
        )
        channel_jitter = rng.normal(0.0, 2.0, size=(small_h, small_w, 3))
        noise = np.clip(noise + channel_jitter, 0, 255).astype(np.uint8)
        noise_img = Image.fromarray(noise, mode="RGB").resize(
            (width, height), RESAMPLE_BICUBIC
        )
        texture = (
            texture * (1.0 - alpha) + np.asarray(noise_img).astype(np.float32) * alpha
        )

    texture_img = Image.fromarray(np.clip(texture, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(texture_img, "RGBA")

    for spacing in (int(rng.integers(8, 15)), int(rng.integers(18, 30))):
        hatch_color = sample_cloth_color(
            alpha=int(rng.integers(24, 70)), jitter_scale=14.0
        )
        offset = int(rng.integers(0, spacing))
        for x in range(-height, width + height, spacing):
            draw.line(
                (x + offset, 0, x + height + offset, height), fill=hatch_color, width=1
            )
        for y in range(-width, height + width, spacing):
            draw.line(
                (0, y + offset, width, y + width + offset), fill=hatch_color, width=1
            )

    object_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    object_draw = ImageDraw.Draw(object_layer, "RGBA")
    for _ in range(int(rng.integers(10, 18))):
        color = sample_object_color(alpha=int(rng.integers(105, 185)))
        shadow = (0, 0, 0, int(rng.integers(35, 80)))
        object_type = int(rng.integers(0, 4))
        center_x = int(rng.integers(0, width))
        center_y = int(rng.integers(0, height))
        obj_w = int(rng.integers(max(14, width // 24), max(24, width // 6)))
        obj_h = int(rng.integers(max(10, height // 30), max(18, height // 8)))
        depth = int(
            rng.integers(max(5, min(obj_w, obj_h) // 5), max(8, min(obj_w, obj_h) // 2))
        )
        x1 = center_x - obj_w // 2
        y1 = center_y - obj_h // 2
        x2 = center_x + obj_w // 2
        y2 = center_y + obj_h // 2
        dx = int(rng.integers(3, 10))
        dy = int(rng.integers(3, 10))
        if object_type == 0:
            object_draw.rectangle((x1 + dx, y1 + dy, x2 + dx, y2 + dy), fill=shadow)
            front = (x1, y1 + depth, x2, y2 + depth)
            top = [
                (x1, y1 + depth),
                (x1 + depth, y1),
                (x2 + depth, y1),
                (x2, y1 + depth),
            ]
            side = [
                (x2, y1 + depth),
                (x2 + depth, y1),
                (x2 + depth, y2),
                (x2, y2 + depth),
            ]
            object_draw.polygon(top, fill=shade_color(color, 1.22))
            object_draw.rectangle(front, fill=color)
            object_draw.polygon(side, fill=shade_color(color, 0.72))
            object_draw.line(
                top + [top[0]], fill=shade_color(color, 0.48, color[3]), width=1
            )
        elif object_type == 1:
            object_draw.rectangle((x1 + dx, y1 + dy, x2 + dx, y2 + dy), fill=shadow)
            box_depth = max(4, depth // 2)
            front = (x1, y1 + box_depth, x2, y2 + box_depth)
            top = [
                (x1, y1 + box_depth),
                (x1 + box_depth, y1),
                (x2 + box_depth, y1),
                (x2, y1 + box_depth),
            ]
            side = [
                (x2, y1 + box_depth),
                (x2 + box_depth, y1),
                (x2 + box_depth, y2),
                (x2, y2 + box_depth),
            ]
            object_draw.polygon(top, fill=shade_color(color, 1.18))
            object_draw.rectangle(front, fill=color)
            object_draw.polygon(side, fill=shade_color(color, 0.70))
        elif object_type == 2:
            object_draw.ellipse((x1 + dx, y1 + dy, x2 + dx, y2 + dy), fill=shadow)
            top_h = max(4, obj_h // 4)
            body = (x1, y1 + top_h // 2, x2, y2 - top_h // 2)
            object_draw.rectangle(body, fill=shade_color(color, 0.88))
            object_draw.ellipse((x1, y1, x2, y1 + top_h), fill=shade_color(color, 1.18))
            object_draw.ellipse((x1, y2 - top_h, x2, y2), fill=shade_color(color, 0.70))
            object_draw.arc(
                (x1, y2 - top_h, x2, y2),
                0,
                180,
                fill=shade_color(color, 0.45, color[3]),
                width=1,
            )
        else:
            points = [
                (
                    int(center_x + rng.normal(0, obj_w * 0.42)),
                    int(center_y + rng.normal(0, obj_h * 0.42)),
                )
                for _ in range(int(rng.integers(5, 9)))
            ]
            object_draw.polygon([(x + dx, y + dy) for x, y in points], fill=shadow)
            object_draw.polygon(points, fill=color)
            highlight = shade_color(color, 1.20, max(45, color[3] // 2))
            object_draw.line(points[:3], fill=highlight, width=2)
    object_layer = object_layer.filter(
        ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 1.2)))
    )
    texture_img = Image.alpha_composite(
        texture_img.convert("RGBA"), object_layer
    ).convert("RGB")

    dot_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    dot_draw = ImageDraw.Draw(dot_layer, "RGBA")
    for _ in range(int(rng.integers(220, 420))):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        radius = int(rng.integers(1, 3))
        color = sample_cloth_color(alpha=int(rng.integers(18, 58)), jitter_scale=20.0)
        dot_draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    texture_img = Image.alpha_composite(texture_img.convert("RGBA"), dot_layer).convert(
        "RGB"
    )
    sharp_layer = texture_img.filter(
        ImageFilter.UnsharpMask(radius=2, percent=135, threshold=3)
    )
    texture_img = Image.blend(texture_img, sharp_layer, 0.25)
    texture_img = texture_img.filter(ImageFilter.GaussianBlur(radius=0.65))
    texture_img = Image.blend(texture_img, sharp_layer, 0.35)
    texture_tensor = TF.to_tensor(texture_img)
    if return_main_tone:
        return texture_tensor, tone_name, main_tone
    return texture_tensor


def blend_texture_with_real_background(
    original_img,
    texture,
    seed=None,
    allow_original_style=True,
    preserve_mask=None,
):
    """Replace black chroma-keyed regions using the online compositing logic."""
    texture = texture.to(device=original_img.device, dtype=original_img.dtype)
    if texture.shape[-2:] != original_img.shape[-2:]:
        texture = F.interpolate(
            texture[None],
            size=original_img.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0]

    key_mask = make_black_chroma_key_mask(original_img, preserve_mask=preserve_mask)
    textured = original_img * (1.0 - key_mask) + texture * key_mask
    return torch.clamp(textured, 0, 1), "direct"


def compose_with_texture_background(
    foreground_img, foreground_mask, textured_background
):
    """Use a provided real-background-plus-texture outside mask and foreground inside mask."""
    mask = mask_to_image_shape(foreground_mask, foreground_img)
    textured_background = textured_background.to(
        device=foreground_img.device, dtype=foreground_img.dtype
    )
    if textured_background.shape[-2:] != foreground_img.shape[-2:]:
        textured_background = F.interpolate(
            textured_background[None],
            size=foreground_img.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0]
    return textured_background * (1.0 - mask) + foreground_img * mask


def compose_with_random_texture_background(
    original_img,
    foreground_img,
    foreground_mask,
    seed=None,
    return_texture=False,
    allow_original_style=True,
):
    """Chroma-key black regions, add random texture, then keep preserved pixels."""
    if foreground_mask is None:
        return (foreground_img, None, None, None) if return_texture else foreground_img

    height, width = original_img.shape[-2:]
    raw_texture, tone_name, main_tone = make_random_color_texture(
        (width, height), seed=seed, return_main_tone=True
    )
    raw_texture = raw_texture.to(
        device=original_img.device,
        dtype=original_img.dtype,
    )
    textured_background, background_style = blend_texture_with_real_background(
        original_img,
        raw_texture,
        seed=seed,
        allow_original_style=allow_original_style,
        preserve_mask=foreground_mask,
    )
    composed = compose_with_texture_background(
        foreground_img, foreground_mask, textured_background
    )
    if return_texture:
        tone_info = {
            "name": tone_name,
            "rgb": main_tone,
            "background_style": background_style,
        }
        return composed, textured_background, raw_texture, tone_info
    return composed


def load_foreground_mask(mask_path, image_size):
    """Load a saved segmentation mask where non-zero pixels are foreground."""
    mask_img = Image.open(mask_path).convert("L")
    return normalize_foreground_mask(mask_img, image_size)


def detect_foreground_mask_yoloe(
    image_path,
    image_size,
    prompts=DEFAULT_SEGMENT_PROMPTS,
    model_path=DEFAULT_YOLOE_MODEL_PATH,
    conf=0.01,
    iou=0.1,
    max_det=5,
):
    """Segment target prompts with YOLOE and return a foreground mask tensor."""
    try:
        from ultralytics import YOLOE
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is not installed, so YOLOE segmentation cannot run. "
            "Install ultralytics or pass a mask_path."
        ) from exc

    model = YOLOE(str(model_path))
    model.set_classes(list(prompts))
    results = model.predict(str(image_path), conf=conf, iou=iou, max_det=max_det)
    if not results or results[0].masks is None or len(results[0].boxes) == 0:
        raise RuntimeError(f"YOLOE did not find foreground prompts: {prompts}")

    result = results[0]
    orig_h, orig_w = result.orig_img.shape[:2]
    merged_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

    for idx, box in enumerate(result.boxes):
        cls_id = int(box.cls[0].item())
        cls_name = result.names[cls_id]
        if cls_name not in prompts:
            continue

        mask = (result.masks.data[idx].cpu().numpy() * 255).astype(np.uint8)
        mask = np.asarray(
            Image.fromarray(mask).resize((orig_w, orig_h), RESAMPLE_NEAREST)
        )
        merged_mask = np.maximum(merged_mask, mask)

    if not np.any(merged_mask > 0):
        raise RuntimeError(f"YOLOE results did not match requested prompts: {prompts}")

    return normalize_foreground_mask(merged_mask, image_size)


def create_polygon_mask(image_size, polygon_points, reference_size=None):
    """Create a [1, H, W] float mask for the gripper polygon."""
    width, height = image_size
    polygon = np.asarray(polygon_points, dtype=np.float32)
    if polygon.ndim != 2 or polygon.shape[1] != 2:
        raise ValueError("polygon_points must have shape [N, 2].")

    if reference_size is not None:
        ref_width, ref_height = reference_size
        polygon = polygon.copy()
        polygon[:, 0] *= width / float(ref_width)
        polygon[:, 1] *= height / float(ref_height)

    polygon[:, 0] = np.clip(np.round(polygon[:, 0]), 0, width - 1)
    polygon[:, 1] = np.clip(np.round(polygon[:, 1]), 0, height - 1)

    mask_img = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask_img).polygon([tuple(point) for point in polygon], fill=255)
    return normalize_foreground_mask(mask_img, image_size)


def mask_out_tensor_region(img_tensor, mask_tensor, fill_value=0.0):
    mask = mask_to_image_shape(mask_tensor, img_tensor)
    fill = torch.full_like(img_tensor, float(fill_value))
    return img_tensor * (1.0 - mask) + fill * mask


def detect_foreground_mask_yoloe_from_image(
    img,
    model,
    prompts=DEFAULT_SEGMENT_PROMPTS,
    conf=0.01,
    iou=0.1,
    max_det=5,
):
    """Run YOLOE on a PIL image and return a [1, H, W] foreground mask, or None."""
    results = model.predict(
        img, conf=conf, iou=iou, max_det=max_det, verbose=False
    )
    if not results or results[0].masks is None or len(results[0].boxes) == 0:
        return None

    result = results[0]
    orig_h, orig_w = result.orig_img.shape[:2]
    merged_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

    for idx, box in enumerate(result.boxes):
        cls_id = int(box.cls[0].item())
        cls_name = result.names[cls_id]
        if cls_name not in prompts:
            continue

        mask = (result.masks.data[idx].cpu().numpy() * 255).astype(np.uint8)
        mask = np.asarray(
            Image.fromarray(mask).resize((orig_w, orig_h), RESAMPLE_NEAREST)
        )
        merged_mask = np.maximum(merged_mask, mask)

    if not np.any(merged_mask > 0):
        return None

    return normalize_foreground_mask(merged_mask, img.size)


def mask_extends_below_reference(mask_tensor, reference_mask_tensor):
    """Return True if mask has pixels lower than the reference mask's lowest point."""
    if mask_tensor is None:
        return False

    mask = mask_tensor.detach().cpu()[0] > 0.5
    reference_mask = reference_mask_tensor.detach().cpu()[0] > 0.5
    mask_ys = torch.where(mask)[0]
    reference_ys = torch.where(reference_mask)[0]
    if mask_ys.numel() == 0:
        return False
    if reference_ys.numel() == 0:
        return True
    return int(mask_ys.max().item()) > int(reference_ys.max().item())


def gripper_polygon_points_for_image(image_path):
    name = Path(image_path).name
    for (
        camera_serial,
        polygon_points,
    ) in DEFAULT_GRIPPER_POLYGON_POINTS_BY_CAMERA.items():
        if name.startswith(camera_serial):
            return polygon_points
    return DEFAULT_GRIPPER_POLYGON_POINTS


def save_tensor_image(img_tensor, save_path):
    """Save a [3, H, W] tensor image in [0, 1]."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    TF.to_pil_image(torch.clamp(img_tensor.detach().cpu(), 0, 1)).save(save_path)


def save_mask_image(mask_tensor, save_path):
    """Save the foreground mask used by augmentation."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    mask_img = TF.to_pil_image((mask_tensor.detach().cpu() > 0.5).float())
    mask_img.save(save_path)


def save_mask_overlay(
    img_tensor, mask_tensor, save_path, color=(255, 40, 20), alpha=0.42
):
    """Save a quick visual check of the segmentation mask over the original image."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    img = TF.to_pil_image(torch.clamp(img_tensor.detach().cpu(), 0, 1)).convert("RGBA")
    mask = TF.to_pil_image((mask_tensor.detach().cpu() > 0.5).float()).convert("L")
    overlay = Image.new("RGBA", img.size, color + (0,))
    overlay.putalpha(mask.point(lambda value: int(value * alpha)))
    Image.alpha_composite(img, overlay).save(save_path)


def random_brightness(
    img, brightness_range=(0.8, 1.5), seed=None, foreground_mask=None
):
    """随机调整亮度"""
    if seed is not None:
        torch.manual_seed(seed)

    brightness_factor = torch.empty(1).uniform_(*brightness_range).item()
    adjusted = TF.adjust_brightness(img, brightness_factor)
    return apply_foreground_only(img, adjusted, foreground_mask)


def random_color_lighting(
    img,
    color_temp_range=(0.5, 2.0),
    seed=None,
    foreground_mask=None,
    lighting_type=None,
    strength=1.0,
):
    """Apply RGB color lighting, optionally blended with the original image."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")

    if seed is not None:
        torch.manual_seed(seed)

    img_copy = img.clone()

    lighting_types = [
        "warm",  # 暖色（红/橙）
        "cool",  # 冷色（蓝）
        "red",  # 红色光
        "green",  # 绿色光
        "blue",  # 蓝色光
        "purple",  # 紫色光（红+蓝）
        "yellow",  # 黄色光（红+绿）
        "cyan",  # 青色光（绿+蓝）
        "white",  # 白光/保持原色
    ]

    if lighting_type is None:
        lighting_type = lighting_types[
            torch.randint(0, len(lighting_types), (1,)).item()
        ]
    elif lighting_type not in lighting_types:
        raise ValueError(
            f"lighting_type must be one of {lighting_types}, got {lighting_type}"
        )

    lighting_configs = {
        "warm": ((1.2, 1.8), (1.1, 1.5), (0.4, 0.8)),
        "cool": ((0.4, 0.8), (0.6, 0.9), (1.2, 1.8)),
        "red": ((1.3, 2.0), (0.3, 0.7), (0.3, 0.7)),
        "green": ((0.3, 0.7), (1.3, 2.0), (0.3, 0.7)),
        "blue": ((0.3, 0.7), (0.3, 0.7), (1.3, 2.0)),
        "purple": ((1.2, 1.8), (0.3, 0.6), (1.2, 1.8)),
        "yellow": ((1.2, 1.8), (1.2, 1.8), (0.3, 0.7)),
        "cyan": ((0.3, 0.7), (1.2, 1.8), (1.2, 1.8)),
        "white": ((1.0, 1.0), (1.0, 1.0), (1.0, 1.0)),
    }
    config = lighting_configs[lighting_type]
    r_factor = torch.empty(1).uniform_(*config[0]).item()
    g_factor = torch.empty(1).uniform_(*config[1]).item()
    b_factor = torch.empty(1).uniform_(*config[2]).item()

    img_copy[0] = torch.clamp(img_copy[0] * r_factor, 0, 1)
    img_copy[1] = torch.clamp(img_copy[1] * g_factor, 0, 1)
    img_copy[2] = torch.clamp(img_copy[2] * b_factor, 0, 1)
    img_copy = torch.lerp(img, img_copy, strength)

    if foreground_mask is not None:
        img_copy = apply_foreground_only(img, img_copy, foreground_mask)
    return img_copy, lighting_type


def random_color_jitter_with_lighting(
    img,
    brightness=0.3,
    contrast=0.3,
    saturation=0.3,
    color_lighting_prob=0.7,
    seed=None,
    foreground_mask=None,
):
    """随机颜色抖动 + 彩色光照"""
    if seed is not None:
        torch.manual_seed(seed)

    img_copy = img.clone()
    applied_effects = []

    # 随机亮度调整
    if torch.rand(1).item() < 0.6:
        brightness_factor = (
            torch.empty(1).uniform_(1 - brightness, 1 + brightness).item()
        )
        adjusted = TF.adjust_brightness(img_copy, brightness_factor)
        img_copy = apply_foreground_only(img_copy, adjusted, foreground_mask)
        applied_effects.append(f"brightness={brightness_factor:.2f}")

    # 随机对比度调整
    if torch.rand(1).item() < 0.6:
        contrast_factor = torch.empty(1).uniform_(1 - contrast, 1 + contrast).item()
        adjusted = TF.adjust_contrast(img_copy, contrast_factor)
        img_copy = apply_foreground_only(img_copy, adjusted, foreground_mask)
        applied_effects.append(f"contrast={contrast_factor:.2f}")

    # 随机饱和度调整
    if torch.rand(1).item() < 0.6:
        saturation_factor = (
            torch.empty(1).uniform_(1 - saturation, 1 + saturation).item()
        )
        adjusted = TF.adjust_saturation(img_copy, saturation_factor)
        img_copy = apply_foreground_only(img_copy, adjusted, foreground_mask)
        applied_effects.append(f"saturation={saturation_factor:.2f}")

    # 随机彩色光照
    lighting_type = None
    if torch.rand(1).item() < color_lighting_prob:
        img_copy, lighting_type = random_color_lighting(
            img_copy, seed=seed, foreground_mask=foreground_mask
        )
        applied_effects.append(f"lighting={lighting_type}")

    return img_copy, applied_effects, lighting_type


def visualize_augmentations(
    image_path,
    num_samples=6,
    foreground_mask=None,
    mask_path=None,
    output_dir=DEFAULT_OUTPUT_DIR,
    yoloe_prompts=DEFAULT_SEGMENT_PROMPTS,
    yoloe_model_path=DEFAULT_YOLOE_MODEL_PATH,
    show=False,
):
    """可视化数据增强效果"""
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    components_dir = output_dir / "components"
    components_dir.mkdir(parents=True, exist_ok=True)

    # 加载图像
    img = Image.open(image_path).convert("RGB")
    img_tensor = TF.to_tensor(img).unsqueeze(0)  # [1, 3, H, W]

    if foreground_mask is None:
        if mask_path is not None:
            foreground_mask = load_foreground_mask(mask_path, img.size)
            print(f"使用已有前景 mask: {mask_path}")
        else:
            try:
                foreground_mask = detect_foreground_mask_yoloe(
                    image_path,
                    img.size,
                    prompts=yoloe_prompts,
                    model_path=yoloe_model_path,
                )
                print(f"YOLOE 分割前景 prompts: {yoloe_prompts}")
            except RuntimeError as exc:
                print(f"警告: {exc}")
                print(
                    "未获得前景 mask，本次将整张图作为前景处理。建议传入 mask_path 或调整 yoloe_prompts。"
                )
                foreground_mask = torch.ones(
                    (1, img.height, img.width), dtype=torch.float32
                )
    else:
        foreground_mask = normalize_foreground_mask(foreground_mask, img.size)

    save_tensor_image(img_tensor[0], output_dir / "original.png")
    save_mask_image(foreground_mask, output_dir / "foreground_mask.png")
    save_mask_image(foreground_mask, components_dir / "segmentation_mask.png")
    save_mask_overlay(
        img_tensor[0], foreground_mask, components_dir / "segmentation_mask_overlay.png"
    )
    original_foreground = extract_masked_foreground(img_tensor[0], foreground_mask)
    original_background = extract_masked_background(img_tensor[0], foreground_mask)
    save_tensor_image(
        original_foreground,
        components_dir / "original_segmented_foreground_on_black.png",
    )
    save_tensor_image(
        original_background,
        components_dir / "original_real_background_foreground_removed.png",
    )
    save_rgba_foreground(
        img_tensor[0],
        foreground_mask,
        components_dir / "original_segmented_foreground_rgba.png",
    )

    print(f"原始图像形状: {img_tensor.shape}")
    print(f"像素值范围: [{img_tensor.min():.2f}, {img_tensor.max():.2f}]")
    print(f"保存目录: {output_dir}")

    # 复制多份用于批量处理
    batch = img_tensor.repeat(num_samples, 1, 1, 1)

    # 1. 亮度调整
    print("\n1. 应用随机亮度调整...")
    brightness_results = []
    brightness_factors = []
    for i in range(num_samples):
        brightness_factor = np.random.uniform(0.5, 1.8)
        adjusted_full = TF.adjust_brightness(batch[i], brightness_factor)
        adjusted = apply_foreground_only(batch[i], adjusted_full, foreground_mask)
        brightness_results.append(adjusted)
        brightness_factors.append(brightness_factor)
    brightness_batch = torch.stack(brightness_results)

    # 2. 随机彩色光照
    print("2. 应用随机彩色光照...")
    lighting_results = []
    lighting_foregrounds = []
    lighting_backgrounds = []
    lighting_raw_textures = []
    lighting_tones = []
    lighting_types = []
    for i in range(num_samples):
        composed_img, texture_bg, raw_texture, tone_info = (
            compose_with_random_texture_background(
                batch[i], batch[i], foreground_mask, seed=1000 + i, return_texture=True
            )
        )
        lit_img, lighting_type = random_color_lighting(
            composed_img, seed=i, foreground_mask=None
        )
        lighting_results.append(lit_img)
        lighting_foregrounds.append(lit_img)
        lighting_backgrounds.append(texture_bg)
        lighting_raw_textures.append(raw_texture)
        lighting_tones.append(tone_info)
        lighting_types.append(lighting_type)
    lighting_batch = torch.stack(lighting_results)

    # 3. 亮度 + 彩色光照 组合
    print("3. 应用亮度+彩色光照组合...")
    combined_results = []
    combined_foregrounds = []
    combined_backgrounds = []
    combined_raw_textures = []
    combined_tones = []
    combined_descriptions = []

    for i in range(num_samples):
        img_copy = batch[i].clone()

        if i % 3 == 0:
            # 暗色调 + 暖色光
            dark_img = TF.adjust_brightness(img_copy, 0.6)
            img_copy = apply_foreground_only(img_copy, dark_img, foreground_mask)
            combined_descriptions.append("Dark + Global Light")
        elif i % 3 == 1:
            # 亮色调 + 冷色光
            bright_img = TF.adjust_brightness(img_copy, 1.5)
            img_copy = apply_foreground_only(img_copy, bright_img, foreground_mask)
            combined_descriptions.append("Bright + Global Light")
        else:
            # 颜色抖动 + 彩色光照
            img_copy, applied, lighting_type = random_color_jitter_with_lighting(
                img_copy,
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                color_lighting_prob=0.0,
                seed=i,
                foreground_mask=foreground_mask,
            )
            combined_descriptions.append("Color Jitter + Global Light")

        combined_foregrounds.append(img_copy)
        img_copy, texture_bg, raw_texture, tone_info = (
            compose_with_random_texture_background(
                batch[i], img_copy, foreground_mask, seed=2000 + i, return_texture=True
            )
        )
        img_copy, lighting_type = random_color_lighting(
            img_copy, seed=i, foreground_mask=None
        )
        if i % 3 == 0:
            combined_descriptions[-1] = f"Dark + {lighting_type.capitalize()} Light"
        elif i % 3 == 1:
            combined_descriptions[-1] = f"Bright + {lighting_type.capitalize()} Light"
        else:
            combined_descriptions[-1] = (
                f"Color Jitter + {lighting_type.capitalize()} Light"
            )
        combined_backgrounds.append(texture_bg)
        combined_raw_textures.append(raw_texture)
        combined_tones.append(tone_info)

        combined_results.append(img_copy)

    combined_batch = torch.stack(combined_results)

    # 4. 极端光照效果展示
    print("4. 应用极端光照效果...")
    extreme_results = []
    extreme_types = []

    extreme_configs = [
        ("Very Dark", 0.3, None),
        ("Very Bright", 2.0, None),
        ("Extreme Warm", 1.0, "warm"),
        ("Extreme Cool", 1.0, "cool"),
        ("Extreme Red", 1.0, "red"),
        ("Extreme Blue", 1.0, "blue"),
    ]

    for i, (name, brightness_factor, lighting_type) in enumerate(extreme_configs):
        if i >= num_samples:
            break
        img_copy = batch[0].clone()
        if brightness_factor != 1.0:
            bright_img = TF.adjust_brightness(img_copy, brightness_factor)
            img_copy = apply_foreground_only(img_copy, bright_img, foreground_mask)
        if lighting_type:
            img_copy, _ = random_color_lighting(
                img_copy,
                seed=i,
                foreground_mask=None,
                lighting_type=lighting_type,
            )
        extreme_results.append(img_copy)
        extreme_types.append(name)

    extreme_batch = torch.stack(extreme_results) if extreme_results else None

    # 可视化
    fig, axes = plt.subplots(4, num_samples, figsize=(num_samples * 2.5, 10))

    # 原始图像（第一行）
    for j in range(num_samples):
        axes[0, j].imshow(batch[j].permute(1, 2, 0).cpu().numpy())
        axes[0, j].axis("off")
        if j == 0:
            axes[0, j].set_title("Original", fontsize=12, fontweight="bold")

    # 亮度调整（第二行）
    for j in range(num_samples):
        axes[1, j].imshow(brightness_batch[j].permute(1, 2, 0).cpu().numpy())
        axes[1, j].axis("off")
        if j == 0:
            axes[1, j].set_title(
                "Brightness\nAdjustment", fontsize=12, fontweight="bold"
            )
        axes[1, j].set_xlabel(f"factor={brightness_factors[j]:.2f}", fontsize=8)

    # 随机彩色光照（第三行）
    for j in range(num_samples):
        axes[2, j].imshow(lighting_batch[j].permute(1, 2, 0).cpu().numpy())
        axes[2, j].axis("off")
        if j == 0:
            axes[2, j].set_title(
                "Color Lighting\n+ Texture BG", fontsize=12, fontweight="bold"
            )
        # 根据光照类型设置标签颜色
        label_color = (
            "red"
            if "warm" in lighting_types[j] or "red" in lighting_types[j]
            else (
                "blue"
                if "cool" in lighting_types[j] or "blue" in lighting_types[j]
                else "green" if "green" in lighting_types[j] else "purple"
            )
        )
        axes[2, j].set_xlabel(
            lighting_types[j], fontsize=9, fontweight="bold", color=label_color
        )

    # 组合增强（第四行）
    for j in range(num_samples):
        axes[3, j].imshow(combined_batch[j].permute(1, 2, 0).cpu().numpy())
        axes[3, j].axis("off")
        if j == 0:
            axes[3, j].set_title(
                "Combined\n+ Texture BG", fontsize=12, fontweight="bold"
            )
        axes[3, j].set_xlabel(
            combined_descriptions[j], fontsize=7, rotation=45, ha="right"
        )

    plt.suptitle(
        "Data Augmentation Visualization\n(Brightness & Color Lighting Effects)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_dir / "augmentation_grid.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    # 额外显示详细的光照效果对比
    fig2, axes2 = plt.subplots(3, 3, figsize=(15, 12))
    axes2 = axes2.flatten()

    # 展示不同的光照效果
    test_img = batch[0]

    # 原始图像
    axes2[0].imshow(test_img.permute(1, 2, 0).cpu().numpy())
    axes2[0].set_title("Original (No Lighting)", fontsize=12, fontweight="bold")
    axes2[0].axis("off")

    # 暖色光
    warm_img, warm_bg, warm_raw, warm_tone = compose_with_random_texture_background(
        test_img, test_img, foreground_mask, seed=3001, return_texture=True
    )
    warm_img, _ = random_color_lighting(
        warm_img, seed=42, foreground_mask=None, lighting_type="warm"
    )
    warm_fg = warm_img
    axes2[1].imshow(warm_img.permute(1, 2, 0).cpu().numpy())
    axes2[1].set_title("Warm Light (Red/Yellow)", fontsize=12)
    axes2[1].axis("off")

    # 冷色光
    cool_img, cool_bg, cool_raw, cool_tone = compose_with_random_texture_background(
        test_img, test_img, foreground_mask, seed=3002, return_texture=True
    )
    cool_img, _ = random_color_lighting(
        cool_img, seed=43, foreground_mask=None, lighting_type="cool"
    )
    cool_fg = cool_img
    axes2[2].imshow(cool_img.permute(1, 2, 0).cpu().numpy())
    axes2[2].set_title("Cool Light (Blue)", fontsize=12)
    axes2[2].axis("off")

    # 红色光
    red_img, red_bg, red_raw, red_tone = compose_with_random_texture_background(
        test_img, test_img, foreground_mask, seed=3003, return_texture=True
    )
    red_img, _ = random_color_lighting(
        red_img, seed=44, foreground_mask=None, lighting_type="red"
    )
    red_fg = red_img
    axes2[3].imshow(red_img.permute(1, 2, 0).cpu().numpy())
    axes2[3].set_title("Red Light", fontsize=12)
    axes2[3].axis("off")

    # 绿色光
    green_img, green_bg, green_raw, green_tone = compose_with_random_texture_background(
        test_img, test_img, foreground_mask, seed=3004, return_texture=True
    )
    green_img, _ = random_color_lighting(
        green_img, seed=45, foreground_mask=None, lighting_type="green"
    )
    green_fg = green_img
    axes2[4].imshow(green_img.permute(1, 2, 0).cpu().numpy())
    axes2[4].set_title("Green Light", fontsize=12)
    axes2[4].axis("off")

    # 蓝色光
    blue_img, blue_bg, blue_raw, blue_tone = compose_with_random_texture_background(
        test_img, test_img, foreground_mask, seed=3005, return_texture=True
    )
    blue_img, _ = random_color_lighting(
        blue_img, seed=46, foreground_mask=None, lighting_type="blue"
    )
    blue_fg = blue_img
    axes2[5].imshow(blue_img.permute(1, 2, 0).cpu().numpy())
    axes2[5].set_title("Blue Light", fontsize=12)
    axes2[5].axis("off")

    # 紫色光
    purple_img, purple_bg, purple_raw, purple_tone = (
        compose_with_random_texture_background(
            test_img, test_img, foreground_mask, seed=3006, return_texture=True
        )
    )
    purple_img, _ = random_color_lighting(
        purple_img, seed=47, foreground_mask=None, lighting_type="purple"
    )
    purple_fg = purple_img
    axes2[6].imshow(purple_img.permute(1, 2, 0).cpu().numpy())
    axes2[6].set_title("Purple Light", fontsize=12)
    axes2[6].axis("off")

    # 黄色光
    yellow_img, yellow_bg, yellow_raw, yellow_tone = (
        compose_with_random_texture_background(
            test_img, test_img, foreground_mask, seed=3007, return_texture=True
        )
    )
    yellow_img, _ = random_color_lighting(
        yellow_img, seed=48, foreground_mask=None, lighting_type="yellow"
    )
    yellow_fg = yellow_img
    axes2[7].imshow(yellow_img.permute(1, 2, 0).cpu().numpy())
    axes2[7].set_title("Yellow Light", fontsize=12)
    axes2[7].axis("off")

    # 青色光
    cyan_img, cyan_bg, cyan_raw, cyan_tone = compose_with_random_texture_background(
        test_img, test_img, foreground_mask, seed=3008, return_texture=True
    )
    cyan_img, _ = random_color_lighting(
        cyan_img, seed=49, foreground_mask=None, lighting_type="cyan"
    )
    cyan_fg = cyan_img
    axes2[8].imshow(cyan_img.permute(1, 2, 0).cpu().numpy())
    axes2[8].set_title("Cyan Light", fontsize=12)
    axes2[8].axis("off")

    plt.suptitle(
        "Different Global Color Lighting + Tablecloth Background",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    fig2.savefig(output_dir / "color_lighting_grid.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig2)

    # 显示亮度对比效果
    fig3, axes3 = plt.subplots(2, 3, figsize=(12, 8))
    axes3 = axes3.flatten()

    brightness_levels = [0.3, 0.6, 0.8, 1.0, 1.5, 2.0]
    for i, level in enumerate(brightness_levels):
        bright_img = TF.adjust_brightness(test_img, level)
        img_copy = apply_foreground_only(test_img, bright_img, foreground_mask)
        axes3[i].imshow(img_copy.permute(1, 2, 0).cpu().numpy())
        axes3[i].set_title(f"Brightness: {level}", fontsize=12)
        axes3[i].axis("off")

    plt.suptitle("Brightness Adjustment Levels", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig3.savefig(output_dir / "brightness_grid.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig3)

    lighting_examples = {
        "warm": (warm_img, warm_fg, warm_bg, warm_raw, warm_tone),
        "cool": (cool_img, cool_fg, cool_bg, cool_raw, cool_tone),
        "red": (red_img, red_fg, red_bg, red_raw, red_tone),
        "green": (green_img, green_fg, green_bg, green_raw, green_tone),
        "blue": (blue_img, blue_fg, blue_bg, blue_raw, blue_tone),
        "purple": (purple_img, purple_fg, purple_bg, purple_raw, purple_tone),
        "yellow": (yellow_img, yellow_fg, yellow_bg, yellow_raw, yellow_tone),
        "cyan": (cyan_img, cyan_fg, cyan_bg, cyan_raw, cyan_tone),
    }
    tone_log_lines = []

    for i in range(num_samples):
        save_tensor_image(brightness_batch[i], output_dir / f"brightness_{i:02d}.png")
        save_tensor_image(
            lighting_batch[i],
            output_dir / f"color_lighting_{i:02d}_{lighting_types[i]}.png",
        )
        save_tensor_image(
            lighting_backgrounds[i],
            components_dir
            / f"color_lighting_{i:02d}_{lighting_types[i]}_textured_real_background.png",
        )
        save_tensor_image(
            lighting_raw_textures[i],
            components_dir
            / f"color_lighting_{i:02d}_{lighting_types[i]}_raw_texture.png",
        )
        tone_log_lines.append(
            f"color_lighting_{i:02d}_{lighting_types[i]}: "
            f"{lighting_tones[i]['name']} rgb={np.round(lighting_tones[i]['rgb'], 1).tolist()} "
            f"style={lighting_tones[i]['background_style']}"
        )
        save_tensor_image(
            extract_masked_foreground(lighting_foregrounds[i], foreground_mask),
            components_dir
            / f"color_lighting_{i:02d}_{lighting_types[i]}_foreground_only.png",
        )
        safe_description = (
            combined_descriptions[i].lower().replace(" ", "_").replace("+", "plus")
        )
        save_tensor_image(
            combined_batch[i], output_dir / f"combined_{i:02d}_{safe_description}.png"
        )
        save_tensor_image(
            combined_backgrounds[i],
            components_dir
            / f"combined_{i:02d}_{safe_description}_textured_real_background.png",
        )
        save_tensor_image(
            combined_raw_textures[i],
            components_dir / f"combined_{i:02d}_{safe_description}_raw_texture.png",
        )
        tone_log_lines.append(
            f"combined_{i:02d}_{safe_description}: "
            f"{combined_tones[i]['name']} rgb={np.round(combined_tones[i]['rgb'], 1).tolist()} "
            f"style={combined_tones[i]['background_style']}"
        )
        save_tensor_image(
            extract_masked_foreground(combined_foregrounds[i], foreground_mask),
            components_dir / f"combined_{i:02d}_{safe_description}_foreground_only.png",
        )

    for name, (
        composed_tensor,
        foreground_tensor,
        background_tensor,
        raw_texture_tensor,
        tone_info,
    ) in lighting_examples.items():
        save_tensor_image(composed_tensor, output_dir / f"global_{name}_light.png")
        save_tensor_image(
            background_tensor,
            components_dir / f"global_{name}_textured_real_background.png",
        )
        save_tensor_image(
            raw_texture_tensor, components_dir / f"global_{name}_raw_texture.png"
        )
        tone_log_lines.append(
            f"global_{name}: {tone_info['name']} rgb={np.round(tone_info['rgb'], 1).tolist()} "
            f"style={tone_info['background_style']}"
        )
        save_tensor_image(
            extract_masked_foreground(foreground_tensor, foreground_mask),
            components_dir / f"global_{name}_foreground_region.png",
        )
        save_rgba_foreground(
            foreground_tensor,
            foreground_mask,
            components_dir / f"global_{name}_foreground_region_rgba.png",
        )

    (components_dir / "texture_tones.txt").write_text("\n".join(tone_log_lines) + "\n")

    for i, level in enumerate(brightness_levels):
        bright_img = TF.adjust_brightness(test_img, level)
        img_copy = apply_foreground_only(test_img, bright_img, foreground_mask)
        save_tensor_image(
            img_copy, output_dir / f"foreground_brightness_{i:02d}_{level:.1f}.png"
        )

    return {
        "original": batch,
        "foreground_mask": foreground_mask,
        "brightness": brightness_batch,
        "color_lighting": lighting_batch,
        "combined": combined_batch,
        "extreme": extreme_batch,
        "output_dir": output_dir,
    }


def collect_image_paths(input_dir):
    input_dir = Path(input_dir)
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def augment_image_with_training_logic(
    img,
    model,
    prompts=DEFAULT_SEGMENT_PROMPTS,
    gripper_polygon_points=DEFAULT_GRIPPER_POLYGON_POINTS,
    gripper_polygon_reference_size=DEFAULT_GRIPPER_POLYGON_REFERENCE_SIZE,
    background_randomization_ratio=DEFAULT_BACKGROUND_RANDOMIZATION_RATIO,
    seed=0,
    yoloe_conf=0.01,
    yoloe_iou=0.1,
    yoloe_max_det=5,
    color_lighting_type=None,
):
    """Augment one RGB PIL image, using the seed to synchronize a trajectory."""
    rng = np.random.default_rng(seed)
    img_tensor = TF.to_tensor(img)
    augmented = img_tensor
    foreground_mask = None
    status = "kept_original_background"
    texture_seed, brightness_seed, lighting_seed = rng.integers(0, 2**31 - 1, size=3).tolist()
    if rng.random() < background_randomization_ratio:
        gripper_mask = create_polygon_mask(
            img.size, gripper_polygon_points, reference_size=gripper_polygon_reference_size
        )
        yolo_input = mask_out_tensor_region(img_tensor, gripper_mask)
        foreground_mask = detect_foreground_mask_yoloe_from_image(
            TF.to_pil_image(yolo_input), model, prompts=prompts,
            conf=yoloe_conf, iou=yoloe_iou, max_det=yoloe_max_det,
        )
        if foreground_mask is None:
            status = "no_foreground"
        elif not mask_extends_below_reference(foreground_mask, gripper_mask):
            status = "foreground_above_gripper"
        else:
            preserve_mask = torch.clamp(foreground_mask + gripper_mask, 0, 1)
            augmented = compose_with_random_texture_background(
                img_tensor, img_tensor, preserve_mask, seed=texture_seed, allow_original_style=False
            )
            status = "randomized"

    augmented = random_brightness(
        augmented,
        brightness_range=(0.9, 1.6),
        seed=brightness_seed,
    )
    augmented, lighting_type = random_color_lighting(
        augmented,
        seed=lighting_seed,
        foreground_mask=None,
        lighting_type=color_lighting_type,
        strength=DEFAULT_TRAINING_COLOR_LIGHTING_STRENGTH,
    )

    return augmented, {
        "status": status,
        "lighting": lighting_type,
        "has_foreground": foreground_mask is not None,
    }


def load_yoloe(model_path, prompts, background_ratio):
    if background_ratio == 0:
        return None
    from ultralytics import YOLOE

    model = YOLOE(str(model_path))
    model.set_classes(list(prompts))
    model.eval()
    return model


def augment_wrist_images(observation, model, prompts, background_ratio, seed):
    images = {}
    for camera, polygon in WRIST_POLYGONS.items():
        augmented, _ = augment_image_with_training_logic(
            Image.fromarray(observation[camera][0]), model, prompts=prompts,
            gripper_polygon_points=polygon, background_randomization_ratio=background_ratio,
            seed=seed, color_lighting_type=DEFAULT_COLOR_LIGHTING_CYCLE[seed % len(DEFAULT_COLOR_LIGHTING_CYCLE)],
        )
        images[camera] = np.array(TF.to_pil_image(augmented))[None]
    return images


def offline_process_demos(paths, output_dir, model_path, prompts, background_ratio, seed):
    model = load_yoloe(model_path, prompts, background_ratio)
    rng = np.random.default_rng(seed)
    for path in paths:
        with path.open("rb") as stream:
            transitions = pickle.load(stream)
        previous = None
        for transition in transitions:
            if previous is None:
                episode_seed = int(rng.integers(0, 2**31 - 1))
                previous = augment_wrist_images(
                    transition["observations"], model, prompts, background_ratio, episode_seed
                )
            transition["observations"].update(previous)
            previous = augment_wrist_images(
                transition["next_observations"], model, prompts, background_ratio, episode_seed
            )
            transition["next_observations"].update(previous)
            if transition["dones"]:
                previous = None
        output = (output_dir or path.parent) / f"{path.stem}_aug.pkl"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as stream:
            pickle.dump(transitions, stream, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"{len(transitions)} transitions -> {output}")


def offline_process_folder(
    input_dir=DEFAULT_OFFLINE_INPUT_DIR,
    output_dir=DEFAULT_OFFLINE_OUTPUT_DIR,
    yoloe_model_path=DEFAULT_YOLOE_MODEL_PATH,
    prompts=DEFAULT_SEGMENT_PROMPTS,
    background_randomization_ratio=DEFAULT_BACKGROUND_RANDOMIZATION_RATIO,
    seed=0,
):
    """Process all images in a folder and save augmented images to a new folder."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = collect_image_paths(input_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {input_dir}")

    model = load_yoloe(yoloe_model_path, prompts, background_randomization_ratio)

    counts = {}
    for idx, image_path in enumerate(image_paths):
        rel_path = image_path.relative_to(input_dir)
        save_path = output_dir / rel_path
        save_path.parent.mkdir(parents=True, exist_ok=True)

        augmented, info = augment_image_with_training_logic(
            Image.open(image_path).convert("RGB"),
            model,
            prompts=prompts,
            gripper_polygon_points=gripper_polygon_points_for_image(image_path),
            background_randomization_ratio=background_randomization_ratio,
            seed=seed + idx,
            color_lighting_type=DEFAULT_COLOR_LIGHTING_CYCLE[
                idx % len(DEFAULT_COLOR_LIGHTING_CYCLE)
            ],
        )
        save_tensor_image(augmented, save_path)
        counts[info["status"]] = counts.get(info["status"], 0) + 1
        print(
            f"[{idx + 1:04d}/{len(image_paths):04d}] {rel_path} -> {save_path.name} "
            f"({info['status']}, lighting={info['lighting']})"
        )

    print(f"\n完成: {len(image_paths)} 张图片")
    print(f"输出目录: {output_dir}")
    for key, value in sorted(counts.items()):
        print(f"  {key}: {value}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Offline image augmentation for ACT/DP demonstrations or an image folder."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OFFLINE_INPUT_DIR)
    parser.add_argument("--demo-path", type=Path, nargs="+", help="Raw record_demos PKL files.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_YOLOE_MODEL_PATH)
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_SEGMENT_PROMPTS)
    parser.add_argument(
        "--background-ratio",
        type=float,
        default=DEFAULT_BACKGROUND_RANDOMIZATION_RATIO,
        help="Background randomization probability per episode or standalone image. 0 skips YOLOE.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--visualize-single", action="store_true")
    parser.add_argument("--image-path", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.demo_path:
        offline_process_demos(
            args.demo_path, args.output_dir, args.model_path, args.prompts, args.background_ratio, args.seed
        )
    elif args.visualize_single:
        image_path = args.image_path or next(iter(collect_image_paths(args.input_dir)))
        results = visualize_augmentations(
            image_path,
            num_samples=6,
            mask_path=None,
            output_dir=DEFAULT_OUTPUT_DIR,
            yoloe_prompts=args.prompts,
            yoloe_model_path=args.model_path,
            show=False,
        )
        print("\n可视化完成！")
        print(f"生成图片已保存到: {results['output_dir']}")
    else:
        offline_process_folder(
            input_dir=args.input_dir,
            output_dir=args.output_dir or DEFAULT_OFFLINE_OUTPUT_DIR,
            yoloe_model_path=args.model_path,
            prompts=args.prompts,
            background_randomization_ratio=args.background_ratio,
            seed=args.seed,
        )
