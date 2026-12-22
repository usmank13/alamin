"""Draw the five onboard views and the synchronized obstacle inset in the forestry replay."""

from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TILES = {
    "nav_front": ("Front", 15, 48, 256, 192),
    "tool_head": ("Drum intake", 287, 48, 256, 192),
    "nav_left": ("Left", 15, 282, 164, 123),
    "nav_rear": ("Rear", 197, 282, 164, 123),
    "nav_right": ("Right", 379, 282, 164, 123),
}
CHECK_VIEWS = {
    "survey": tuple(TILES),
    "forward": ("nav_front", "tool_head"),
    "pivot": ("nav_front", "nav_rear", "nav_left", "nav_right"),
    "reverse": ("nav_rear", "nav_left", "nav_right"),
}
INK = (232, 234, 237)
VIOLET = (197, 177, 255)


@lru_cache(maxsize=8)
def font(size):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", size
    )


@lru_cache(maxsize=16)
def chrome(active):
    panel = Image.new("RGBA", (559, 450), (15, 18, 22, 255))
    glow = Image.new("RGBA", panel.size)
    glow_draw = ImageDraw.Draw(glow)
    for key in active:
        _, x, y, w, h = TILES[key]
        glow_draw.rounded_rectangle(
            (x - 3, y - 3, x + w + 2, y + h + 2),
            7,
            outline=(175, 137, 255, 240),
            width=5,
        )
    panel = Image.alpha_composite(
        panel, glow.filter(ImageFilter.GaussianBlur(4.5))
    ).convert("RGB")
    d = ImageDraw.Draw(panel)
    d.text((15, 17), "ONBOARD CAMERAS", font=font(14), fill=INK)
    if len(active) == 1:
        status = "Viewing " + TILES[active[0]][0].lower()
    elif len(active) == len(TILES):
        status = "Surround scan"
    else:
        status = next(
            (
                "Checking " + name
                for name, views in CHECK_VIEWS.items()
                if views == active
            ),
            "",
        )
    d.text((542, 16), status, font=font(17), fill=VIOLET, anchor="ra")
    for key, (label, x, y, w, h) in TILES.items():
        selected = key in active
        d.rounded_rectangle(
            (x - 2, y - 2, x + w + 1, y + h + 1),
            6,
            outline=VIOLET if selected else (59, 66, 76),
            width=3 if selected else 1,
        )
        d.text((x, y + h + 8), label, font=font(17), fill=VIOLET if selected else INK)
    return panel


@lru_cache(maxsize=3)
def tile_mask(w, h):
    mask = Image.new("L", (w, h))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), 4, fill=255)
    return mask


def read_tiles(root, idx):
    tiles = {}
    for key, (_, x, y, w, h) in TILES.items():
        folder = "nav" if key == "nav_front" else key
        with Image.open(root / folder / f"{idx:06d}.jpg") as image:
            tiles[key] = image.resize((w, h), Image.Resampling.LANCZOS)
    return tiles


def camera_panel(tiles, active):
    panel = chrome(tuple(active)).copy()
    for key, im in tiles.items():
        _, x, y, w, h = TILES[key]
        panel.paste(im, (x, y), tile_mask(w, h))
    return panel


def grid_card(root, index, row):
    card = Image.new("RGBA", (246, 190))
    d = ImageDraw.Draw(card)
    d.rounded_rectangle(
        (0, 0, 245, 189), 12, fill=(15, 18, 22, 252), outline=(58, 67, 76), width=1
    )
    with Image.open(root / "grid" / f"{index:05d}.png") as image:
        tile = image.resize((200, 144), Image.Resampling.LANCZOS)
    card.paste(tile, (23, 6))
    labels = []
    if row["blocked"]:
        labels.append("Forward")
    if row["reverse_blocked"]:
        labels.append("Reverse")
    if row["pivot_left_blocked"] and row["pivot_right_blocked"]:
        labels.append("Pivots")
    elif row["pivot_left_blocked"]:
        labels.append("Left pivot")
    elif row["pivot_right_blocked"]:
        labels.append("Right pivot")
    message = " / ".join(labels) + " blocked" if labels else "Travel clear"
    if not row["warm"]:
        message = "Collecting depth"
    color = (255, 190, 120) if labels else (142, 211, 193)
    d.ellipse((14, 166, 22, 174), fill=color)
    d.text((30, 160), message, font=font(14 if len(message) > 26 else 16), fill=color)
    return card
