"""Realistic microscopy synthesis through morphology-preserving augmentation.

This is used as the reliable generation path when the GAN checkpoint has
collapsed or produces low-quality samples. It keeps the class morphology from
real training images and creates varied high-resolution training-like images.
"""
import os
import random
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter

from . import config


IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def class_source_dir(class_idx):
    return os.path.join(config.LOW_DATA_DIR, 'train', config.CLASS_NAMES[class_idx])


def list_class_images(class_idx):
    src_dir = class_source_dir(class_idx)
    if not os.path.exists(src_dir):
        return []
    return [
        os.path.join(src_dir, name)
        for name in sorted(os.listdir(src_dir))
        if name.lower().endswith(IMAGE_EXTS)
    ]


def _annotation_mask(arr):
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    dark = (gray < 90).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    height, width = gray.shape

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        touches_border = x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2
        fill_ratio = area / max(w * h, 1)
        long_thin = (w > 14 and h < 14) or (h > 14 and w < 14)
        rectangular_piece = w > 10 and h > 10 and (w / max(h, 1) > 1.8 or h / max(w, 1) > 1.8)
        outline_piece = 14 <= w <= 140 and 14 <= h <= 140 and fill_ratio < 0.42
        plausible_box_piece = (
            8 <= area <= 12000
            and (long_thin or rectangular_piece or outline_piece)
            and not touches_border
        )
        if plausible_box_piece:
            mask[labels == label] = 255

    return mask


def _annotation_score(path):
    try:
        with Image.open(path) as image:
            arr = np.asarray(image.convert('RGB'))
        return int((_annotation_mask(arr) > 0).sum())
    except Exception:
        return 0


def _source_style_score(path):
    """Lower is better: prefer square, microscope-circle source frames."""
    try:
        with Image.open(path) as image:
            arr = np.asarray(image.convert('RGB'))
        height, width = arr.shape[:2]
        aspect_penalty = abs(np.log(width / max(height, 1))) * 5000

        corner = max(12, min(width, height) // 12)
        corners = np.concatenate([
            arr[:corner, :corner].reshape(-1, 3),
            arr[:corner, -corner:].reshape(-1, 3),
            arr[-corner:, :corner].reshape(-1, 3),
            arr[-corner:, -corner:].reshape(-1, 3),
        ])
        center = arr[height // 3: 2 * height // 3, width // 3: 2 * width // 3]
        corner_mean = float(corners.mean())
        center_mean = float(center.mean()) if center.size else 255.0

        # Real microscope-field images have dark corners and a bright center.
        field_score = max(corner_mean - 45.0, 0.0) * 80
        center_score = max(145.0 - center_mean, 0.0) * 25
        annotation_score = _annotation_score(path) * 0.35
        return aspect_penalty + field_score + center_score + annotation_score
    except Exception:
        return 1_000_000


def _median_fill(image):
    arr = np.asarray(image.convert('RGB'))
    med = np.median(arr.reshape(-1, 3), axis=0)
    return tuple(int(v) for v in med)


def _crop_inside_smear_field(image, rng):
    """Crop away microscope borders/corners before augmentation."""
    arr = np.asarray(image.convert('RGB'))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    field_mask = (gray > 45).astype(np.uint8) * 255
    kernel = np.ones((15, 15), dtype=np.uint8)
    field_mask = cv2.morphologyEx(field_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(field_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    if w < 64 or h < 64:
        return image

    border_pad = int(max(12, min(w, h) * rng.uniform(0.14, 0.22)))
    left = min(max(x + border_pad, 0), image.width - 1)
    top = min(max(y + border_pad, 0), image.height - 1)
    right = max(min(x + w - border_pad, image.width), left + 1)
    bottom = max(min(y + h - border_pad, image.height), top + 1)

    if right - left < 64 or bottom - top < 64:
        side = int(min(w, h) * 0.68)
        cx = x + w // 2
        cy = y + h // 2
        left = max(0, cx - side // 2)
        top = max(0, cy - side // 2)
        right = min(image.width, left + side)
        bottom = min(image.height, top + side)

    return image.crop((left, top, right, bottom))


def _square_frame_crop(image):
    """Use the full microscope field, cropped only enough to make a square."""
    width, height = image.size
    side = min(width, height)
    left = max(0, (width - side) // 2)
    top = max(0, (height - side) // 2)
    return image.crop((left, top, left + side, top + side))


def _random_resized_crop(image, rng, output_size):
    width, height = image.size
    area = width * height

    for _ in range(12):
        target_area = area * rng.uniform(0.78, 1.0)
        aspect = rng.uniform(0.88, 1.14)
        crop_w = int(round((target_area * aspect) ** 0.5))
        crop_h = int(round((target_area / aspect) ** 0.5))

        if 0 < crop_w <= width and 0 < crop_h <= height:
            left = rng.randint(0, width - crop_w)
            top = rng.randint(0, height - crop_h)
            cropped = image.crop((left, top, left + crop_w, top + crop_h))
            return cropped.resize((output_size, output_size), Image.Resampling.LANCZOS)

    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize(
        (output_size, output_size), Image.Resampling.LANCZOS
    )


def _center_crop_fraction(image, fraction):
    width, height = image.size
    crop_w = max(1, int(width * fraction))
    crop_h = max(1, int(height * fraction))
    left = (width - crop_w) // 2
    top = (height - crop_h) // 2
    return image.crop((left, top, left + crop_w, top + crop_h)).resize(
        (width, height), Image.Resampling.LANCZOS
    )


def _apply_microscope_circle(image, rng):
    """Place the smear patch inside a clean circular microscope field."""
    arr = np.asarray(image.convert('RGB')).astype(np.float32)
    height, width = arr.shape[:2]
    yy, xx = np.ogrid[:height, :width]
    cx = (width - 1) / 2
    cy = (height - 1) / 2
    radius = min(width, height) * rng.uniform(0.46, 0.49)
    distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    edge_softness = max(2.0, min(width, height) * 0.012)
    alpha = np.clip((radius - distance) / edge_softness, 0.0, 1.0)
    alpha = alpha[..., None]

    # Keep the outside like the real microscope photos: dark corners, not a
    # diagonal crop fill.
    outside = np.zeros_like(arr)
    outside[:] = np.array([10, 9, 17], dtype=np.float32)
    circled = arr * alpha + outside * (1.0 - alpha)
    return Image.fromarray(np.clip(circled, 0, 255).astype(np.uint8), mode='RGB')


def _normalize_stain(image, rng):
    """Gently push colors toward the purple/cream microscopy look."""
    arr = np.asarray(image.convert('RGB')).astype(np.float32)
    gray = arr.mean(axis=2)
    bright_mask = gray > 35
    cell_mask = bright_mask & (gray < np.percentile(gray[bright_mask], 72) if bright_mask.any() else gray < 190)

    arr[..., 0] = arr[..., 0] * rng.uniform(0.99, 1.03)
    arr[..., 1] = arr[..., 1] * rng.uniform(0.97, 1.02)
    arr[..., 2] = arr[..., 2] * rng.uniform(1.03, 1.10) + rng.uniform(0, 3)

    arr[cell_mask, 0] += rng.uniform(0, 4)
    arr[cell_mask, 1] -= rng.uniform(1, 6)
    arr[cell_mask, 2] += rng.uniform(7, 18)

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode='RGB')


def _remove_annotation_lines(image):
    """Inpaint dark rectangular annotation outlines from labelled source images."""
    arr = np.asarray(image.convert('RGB'))
    mask = _annotation_mask(arr)

    if mask.max() == 0:
        return image

    mask = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    cleaned = cv2.inpaint(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), mask, 3, cv2.INPAINT_TELEA)
    cleaned = cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cleaned, mode='RGB')


def _augment_image(image, rng, np_rng, output_size):
    image = image.convert('RGB')
    image = _remove_annotation_lines(image)
    image = _square_frame_crop(image)
    image = image.resize((output_size, output_size), Image.Resampling.LANCZOS)

    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.35:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    fill = (10, 9, 17)
    image = image.rotate(
        rng.uniform(-4, 4),
        resample=Image.Resampling.BICUBIC,
        fillcolor=fill,
    )

    image = _normalize_stain(image, rng)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.94, 1.08))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(1.04, 1.18))
    image = ImageEnhance.Color(image).enhance(rng.uniform(1.02, 1.16))

    if rng.random() < 0.60:
        image = image.filter(ImageFilter.UnsharpMask(radius=1.1, percent=95, threshold=3))
    if rng.random() < 0.12:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.08, 0.22)))

    arr = np.asarray(image).astype(np.float32)
    if rng.random() < 0.55:
        arr += np_rng.normal(0, rng.uniform(0.4, 1.8), arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    image = Image.fromarray(arr, mode='RGB')
    return _apply_microscope_circle(image, rng)


def generate_augmented_samples(
    num_images,
    target_class,
    output_size=256,
    seed=None,
    output_dir=None,
    save=False,
):
    """Return or save realistic class-specific synthetic samples.

    The output files follow the existing SyntheticDataset naming convention:
    synthetic_class{target_class}_idx{n}.png
    """
    sources = list_class_images(target_class)
    if not sources:
        raise FileNotFoundError(
            f"No source images found in {class_source_dir(target_class)}"
        )

    scored_sources = sorted((_source_style_score(path), path) for path in sources)
    keep_count = max(6, len(scored_sources) // 2)
    sources = [path for _, path in scored_sources[:keep_count]]

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    images = []

    if save:
        output_dir = output_dir or config.SYNTHETIC_DIR
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    for idx in range(num_images):
        src_path = rng.choice(sources)
        with Image.open(src_path) as src:
            image = _augment_image(src, rng, np_rng, output_size)

        images.append(image)
        if save:
            image.save(
                os.path.join(output_dir, f'synthetic_class{target_class}_idx{idx}.png'),
                compress_level=3,
            )

    return images
