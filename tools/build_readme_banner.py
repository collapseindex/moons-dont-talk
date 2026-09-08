"""Build the local README pixel animation. Requires Pillow only at build time."""

from datetime import datetime
from pathlib import Path
import math
import random

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SIZE = (600, 180)
SCALE = 2
FRAMES = 48
SEED = 42
COLORS = ["#10151e", "#1a2430", "#293c49", "#416069", "#73d6c8", "#dfeaf5", "#a9cbdc", "#536c7b"]
GLYPHS = {
    "m": ["00000", "00000", "11010", "10101", "10101", "10101", "10101"],
    "o": ["00000", "00000", "01110", "10001", "10001", "10001", "01110"],
    "n": ["00000", "00000", "11110", "10001", "10001", "10001", "10001"],
    "s": ["00000", "00000", "01111", "10000", "01110", "00001", "11110"],
    "d": ["00001", "00001", "01111", "10001", "10001", "10001", "01111"],
    "t": ["00100", "00100", "11111", "00100", "00100", "00101", "00010"],
    "a": ["00000", "00000", "01110", "00001", "01111", "10001", "01111"],
    "l": ["01100", "00100", "00100", "00100", "00100", "00100", "01110"],
    "k": ["10000", "10000", "10010", "10100", "11000", "10100", "10010"],
}


def wordmark(draw: ImageDraw.ImageDraw) -> None:
    """Draw the brand with a hand-pixelled lowercase alphabet."""
    x, y, unit = 219, 52, 3
    for letter in "moons dont talk":
        if letter != " ":
            for row, cells in enumerate(GLYPHS[letter]):
                for col, cell in enumerate(cells):
                    if cell == "1":
                        left, top = x + col * unit, y + row * unit
                        draw.rectangle((left, top, left + unit - 1, top + unit - 1), fill=5)
        x += 6 * unit


def frame(index: int, stars: list[tuple[int, int, int]]) -> Image.Image:
    """Render one frame on a shared palette with crisp nearest-neighbor pixels."""
    image = Image.new("P", SIZE, 0)
    palette = [int(color[i:i + 2], 16) for color in COLORS for i in (1, 3, 5)]
    image.putpalette(palette + [0] * (768 - len(palette)))
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, 591, 171), outline=2)
    draw.line((199, 36, 199, 144), fill=2)
    for x, y, offset in stars:
        bright = (index + offset) % FRAMES < 16
        draw.point((x, y), fill=4 if bright else 2)
        if bright and offset % 3 == 0:
            draw.line((x - 2, y, x + 2, y), fill=4)
            draw.line((x, y - 2, x, y + 2), fill=4)
    bob = round(3 * math.sin(index * math.tau / FRAMES))
    x, y, unit = 57, 35 + bob, 3
    shape = [(11, 2), (21, 2), (21, 4), (25, 4), (25, 7), (28, 7), (28, 11),
             (30, 11), (30, 21), (28, 21), (28, 25), (25, 25), (25, 28),
             (21, 28), (21, 30), (11, 30), (11, 28), (7, 28), (7, 25),
             (4, 25), (4, 21), (2, 21), (2, 11), (4, 11), (4, 7), (7, 7), (7, 4), (11, 4)]
    draw.polygon([(x + a * unit, y + b * unit) for a, b in shape], fill=5)
    for a, b, w, h, color in [(4, 12, 2, 8, 6), (7, 21, 3, 4, 6), (11, 26, 6, 2, 6),
                               (12, 5, 4, 3, 6), (23, 10, 3, 4, 6), (18, 24, 5, 2, 6),
                               (10, 18, 3, 1, 4), (23, 18, 3, 1, 4),
                               (15, 19, 2, 2, 0), (17, 21, 2, 1, 0), (19, 19, 2, 2, 0)]:
        draw.rectangle((x + a*unit, y + b*unit, x + (a+w)*unit-1, y + (b+h)*unit-1), fill=color)
    eye_height = 1 if index in (31, 32, 33) else 3
    for a in (11, 21):
        draw.rectangle((x+a*unit, y+14*unit, x+(a+2)*unit-1, y+(14+eye_height)*unit-1), fill=0)
    draw.rectangle((85 + bob, 141, 125 - bob, 143), fill=2)
    wordmark(draw)
    font = ImageFont.load_default()
    draw.text((219, 87), "Moons don't talk. Receipts do.", font=font, fill=6)
    draw.text((219, 117), "PREFLIGHT  /  TRAIN  /  VERIFY", font=font, fill=4)
    draw.text((219, 139), "Every run leaves a trail.", font=font, fill=7)
    return image.resize((SIZE[0]*SCALE, SIZE[1]*SCALE), Image.Resampling.NEAREST)


def main() -> None:
    """Write timestamped GIF/PNG assets and update the README banner links."""
    folder = ROOT / "data" / "exports" / "readme"
    folder.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S") + "_readme-banner_pixel-moon_1200x360_s42"
    rng = random.Random(SEED)
    stars = [(rng.randrange(22, 181), rng.randrange(20, 158), rng.randrange(FRAMES)) for _ in range(23)]
    frames = [frame(index, stars) for index in range(FRAMES)]
    gif, png = folder / (stem + ".gif"), folder / (stem + ".png")
    frames[0].save(png)
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=False)
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- pixel-banner:start -->", "<!-- pixel-banner:end -->"
    banner = (f"{start}\n![moons dont talk: a floating pixel moon with twinkling stars.]"
              f"({gif.relative_to(ROOT).as_posix()})\n\n"
              f"[View the still banner]({png.relative_to(ROOT).as_posix()})\n{end}")
    if start in text:
        before, remainder = text.split(start, 1)
        _, after = remainder.split(end, 1)
        text = before + banner + after
    else:
        text = banner + "\n\n" + text
    readme.write_text(text, encoding="utf-8")
    print(gif)
    print(png)
    print(f"GIF: {gif.stat().st_size:,} bytes; {FRAMES} source frames; 4.8 seconds")


if __name__ == "__main__":
    main()
