
"""Generate synthetic hand gesture illustrations for pipeline testing.
These are NOT real photographs or real-world evaluation data.
"""

from pathlib import Path
import argparse
import random

from PIL import Image, ImageDraw, ImageFilter


CLASSES = [
    "open_palm", "fist", "one", "two", "three",
    "four", "five", "thumbs_up", "thumbs_down", "ok",
    "peace", "rock", "call_me", "stop", "point_left",
]

PATTERNS = {
    "open_palm": [0.31, 0.39, 0.41, 0.36, 0.27],
    "fist": [0.02, 0.02, 0.02, 0.02, 0.02],
    "one": [0.02, 0.39, 0.02, 0.02, 0.02],
    "two": [0.02, 0.39, 0.41, 0.02, 0.02],
    "three": [0.02, 0.39, 0.41, 0.36, 0.02],
    "four": [0.02, 0.39, 0.41, 0.36, 0.27],
    "five": [0.31, 0.39, 0.41, 0.36, 0.27],
    "thumbs_up": [0.42, 0.02, 0.02, 0.02, 0.02],
    "thumbs_down": [-0.20, 0.02, 0.02, 0.02, 0.02],
    "ok": [0.02, 0.25, 0.28, 0.02, 0.02],
    "peace": [0.02, 0.39, 0.41, 0.02, 0.02],
    "rock": [0.30, 0.39, 0.02, 0.02, 0.27],
    "call_me": [0.32, 0.02, 0.02, 0.02, 0.25],
    "stop": [0.31, 0.39, 0.41, 0.36, 0.27],
    "point_left": [0.02, 0.39, 0.02, 0.02, 0.02],
}


# Finger spacing multipliers for visually distinct poses.
SPACING = {
    "open_palm": 1.45,
    "five": 1.05,
    "stop": 0.65,
    "peace": 1.55,
    "two": 0.80,
}


def draw_hand(label, size, rng):
    bg = rng.choice([
        (248, 248, 244),
        (238, 243, 247),
        (250, 244, 236),
    ])

    skin = rng.choice([
        (190, 125, 83),
        (215, 157, 116),
        (156, 99, 68),
    ])

    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    cx = size // 2 + rng.randint(-5, 5)
    width = max(7, int(size * 0.052))

    # Palm
    palm_width = size * 0.19

    draw.rounded_rectangle(
        (
            cx - palm_width,
            size * 0.39,
            cx + palm_width,
            size * 0.78,
        ),
        radius=int(size * 0.10),
        fill=skin,
    )

    # Gesture-specific finger spacing
    spacing = size * 0.073
    spacing *= SPACING.get(label, 1.0)
    spacing *= rng.uniform(0.97, 1.03)

    finger_x = [
        cx - 2 * spacing,
        cx - spacing,
        cx,
        cx + spacing,
        cx + 2 * spacing,
    ]

    for i, height in enumerate(PATTERNS[label]):
        x = finger_x[i]

        if label == "thumbs_down" and i == 0:
            top, bottom = size * 0.66, size * 0.91

        elif label == "thumbs_up" and i == 0:
            top, bottom = size * 0.22, size * 0.55

        else:
            top = size * (0.39 - height)

            if height <= 0.05:
                top = size * 0.36

            bottom = size * 0.49

        draw.rounded_rectangle(
            (
                x - width / 2,
                top,
                x + width / 2,
                bottom,
            ),
            radius=width // 2,
            fill=skin,
        )

    # Thumb position
    if label == "stop":
        # Thumb tucked closer to the palm
        draw.rounded_rectangle(
            (
                cx - size * 0.18,
                size * 0.53,
                cx - size * 0.10,
                size * 0.68,
            ),
            radius=width // 2,
            fill=skin,
        )

    elif label not in ("thumbs_up", "thumbs_down"):
        thumb_extension = (
            size * 0.27 if label == "open_palm"
            else size * 0.23
        )

        draw.rounded_rectangle(
            (
                cx - thumb_extension,
                size * 0.51,
                cx - size * 0.12,
                size * 0.67,
            ),
            radius=width // 2,
            fill=skin,
        )

    # Small visual variation
    if rng.random() < 0.5:
        draw.arc(
            (
                cx - size * 0.12,
                size * 0.48,
                cx + size * 0.12,
                size * 0.72,
            ),
            5,
            175,
            fill=tuple(max(0, c - 35) for c in skin),
            width=2,
        )

    # Point-left gesture is horizontal
    if label == "point_left":
        img = img.rotate(
            90,
            resample=Image.Resampling.BICUBIC,
            fillcolor=bg,
        )

    # Small random rotation
    img = img.rotate(
        rng.uniform(-9, 9),
        resample=Image.Resampling.BICUBIC,
        fillcolor=bg,
    )

    if rng.random() < 0.35:
        img = img.filter(
            ImageFilter.GaussianBlur(
                radius=rng.uniform(0, 0.7)
            )
        )

    return img


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        default="data/synthetic",
    )

    parser.add_argument(
        "--per-class",
        type=int,
        default=120,
    )

    parser.add_argument(
        "--size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.per_class < 1 or args.size < 64:
        parser.error("per-class must be positive and size >= 64")

    rng = random.Random(args.seed)
    root = Path(args.output)

    for label in CLASSES:
        folder = root / label
        folder.mkdir(parents=True, exist_ok=True)

        for i in range(args.per_class):
            image = draw_hand(label, args.size, rng)

            image.save(
                folder / f"{label}_{i + 1:04d}.png"
            )

    total = len(CLASSES) * args.per_class

    print(
        f"Generated {total} synthetic images "
        f"in {root.resolve()}"
    )

    print(
        "WARNING: Synthetic illustrations, "
        "NOT real-world photos or evaluation data."
    )


if __name__ == "__main__":
    main()
