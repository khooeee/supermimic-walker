"""Film a trained walker speeding up and slowing down: uv run scripts/animate.py

Run scripts/train.py first.
"""

import argparse
import math

from PIL import Image, ImageDraw, ImageFont

from supermimic_walker.walker_view import WalkerView

SPEEDS = (0.0, 0.7, 1.4, 2.0, 1.0)  # m/s, held for 2 seconds each
WIDTH, HEIGHT, SCALE = 720, 330, 2  # drawn at twice the size, then shrunk to smooth edges
METRE, FLOOR = 170, 285  # pixels
INK, MUTED, LINE = "#191919", "#666666", "#d0d0d0"
COLORS = {"left": "#f47230", "torso": INK, "right": "#257de0"}  # furthest first


def draw(view: WalkerView, big, small) -> Image.Image:
    image = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), "white")
    pen, limbs = ImageDraw.Draw(image), view.limbs()
    middle = next(limb["from"][0] for limb in limbs if limb["name"] == "torso")

    def at(x: float, z: float) -> tuple[float, float]:
        return (WIDTH / 2 + (x - middle) * METRE) * SCALE, (FLOOR - z * METRE) * SCALE

    pen.line((0, FLOOR * SCALE, WIDTH * SCALE, FLOOR * SCALE), fill=LINE, width=2 * SCALE)
    reach = WIDTH / 2 / METRE
    for mark in range(math.ceil(middle - reach), math.floor(middle + reach) + 1):
        x, y = at(mark, 0)
        pen.line((x, y, x, y + 8 * SCALE), fill=MUTED, width=SCALE)
        pen.text((x, y + 20 * SCALE), f"{mark} m", fill=MUTED, font=small, anchor="mm")
    for side, color in COLORS.items():
        for limb in (limb for limb in limbs if limb["name"].startswith(side)):
            radius, ends = limb["radius"] * METRE * SCALE, (at(*limb["from"]), at(*limb["to"]))
            pen.line((*ends[0], *ends[1]), fill=color, width=round(2 * radius))
            for x, y in ends:
                pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    label = f"Asked for {view.speed:.1f} m/s, going {abs(view.data.qvel[0]):.1f} m/s"
    pen.text((20 * SCALE, 16 * SCALE), label, fill=INK, font=big)
    return image.resize((WIDTH, HEIGHT), Image.LANCZOS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", default="runs/supermimic-0.pt")
    parser.add_argument("--out", default="results/walk.gif")
    args = parser.parse_args()
    view = WalkerView(args.controller, SPEEDS[0])
    big, small = (ImageFont.load_default(size=size * SCALE) for size in (16, 12))
    frames, falls = [], 0
    for speed in SPEEDS:
        view.speed = speed
        for t in range(100):
            falls += view.step()
            if t % 2 == 0:
                frames.append(draw(view, big, small))
    palette = frames[len(frames) // 2].quantize(64)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=40, loop=0)
    print(f"Saved {args.out}, {falls} falls")
