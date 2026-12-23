"""Draw fundus-like images in code, labelled SYNTHETIC.

Used for demos, screenshots and smoke tests so that no APTOS or patient image
is ever published in this repository. They carry no clinical meaning.
"""

import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def synthetic_fundus(seed=7, size=900):
    rnd, nprnd = random.Random(seed), np.random.default_rng(seed)
    centre, radius = size / 2, size * 0.467
    disc = (size * 0.71, centre - size * 0.011)
    y, x = np.mgrid[:size, :size]
    d = np.hypot(x - centre, y - centre) / radius
    base = np.stack([205 - 70 * d**2, 98 - 48 * d**2, 48 - 26 * d**2], -1)
    noise = Image.fromarray((nprnd.random((60, 60)) * 255).astype("uint8"))
    base += (np.array(noise.resize((size, size), Image.BICUBIC)) / 255 - 0.5)[..., None] * 14

    def blob(img, cx, cy, r, colour, alpha):
        g = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r))[..., None] * alpha
        return img * (1 - g) + np.array(colour) * g

    base = blob(base, size / 3, centre, size * 0.083, (120, 45, 22), 0.55)
    base = blob(base, *disc, size * 0.051, (255, 215, 140), 0.95)
    image = Image.fromarray(base.clip(0, 255).astype("uint8"))

    vessels = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(vessels)
    step = size * 0.0078

    def vessel(px, py, angle, width, length, turn):
        while length > 0 and width > 1:
            nx, ny = px + step * math.cos(angle), py + step * math.sin(angle)
            draw.line((px, py, nx, ny), fill=150, width=int(width) + 1)
            px, py = nx, ny
            angle += turn + rnd.gauss(0, 0.05)
            length -= step
            width *= 0.988
            if rnd.random() < 0.045:
                vessel(px, py, angle + rnd.choice([-1, 1]) * 0.6, width * 0.65, length * 0.6, turn / 2)

    for angle, turn in ((-2.0, -0.014), (2.0, 0.014), (-1.2, 0.012), (1.2, -0.012), (-2.35, -0.006), (2.35, 0.006)):
        vessel(*disc, angle, size * 0.0122, size * 0.72, turn)
    blurred = vessels.filter(ImageFilter.GaussianBlur(size / 700))
    image = Image.composite(Image.new("RGB", (size, size), (105, 22, 14)), image, blurred)
    mask = Image.fromarray(((d < 1) * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(size / 450))
    image = Image.composite(image, Image.new("RGB", (size, size)), mask)
    ImageDraw.Draw(image).text(
        (centre, size * 0.72), "SYNTHETIC", fill=(255, 235, 215), anchor="mm",
        font=ImageFont.load_default(size * 0.045),
    )
    return image
