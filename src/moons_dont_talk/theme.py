"""One palette, one typeface, one moon, shared by every page mdt renders.

The dashboard and the `mdt ui` app are the same product and must not drift
apart, so the colours live here and nowhere else. These are plain strings
rather than f-string fragments: callers that build CSS inside an f-string
should use `tokens_escaped()`.
"""

from __future__ import annotations

import math
from functools import lru_cache

try:
    from ._font import font_css
except ImportError:                      # a checkout without the generated font still renders
    def font_css() -> str:
        return ""

FONT_STACK = 'Fredoka,ui-rounded,ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif'
MONO_STACK = 'ui-monospace,SFMono-Regular,Menlo,Consolas,monospace'

TOKENS = """
:root {
  --bg:#fbfaf8; --panel:#ffffff; --ink:#1b1a18; --ink2:#57534e; --ink3:#8a837c;
  --rule:#e7e3dd; --accent:#2f6f6a; --accent-soft:#2f6f6a1f; --track:#e7e3dd;
  --pass:#2f6f4f; --warn:#9a6b12; --fail:#a33a2a; --na:#8a837c;
  --sky:#eef1f4; --star:#8fa3b8; --moon-lit:#3f7f88; --moon-dark:#cfd8de;
  --moon-glow:#3f7f8833; --moon-bloom:#5fb0b8;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg:#14161a; --panel:#1b1e24; --ink:#eceae6; --ink2:#b3aea7; --ink3:#8a847c;
    --rule:#2b2f37; --accent:#6fd3c6; --accent-soft:#6fd3c626;
    --pass:#67c28c; --warn:#e0b155; --fail:#f08a75; --na:#8a847c;
    --track:#2b2f37; --sky:#0d1017; --star:#cfe6ff;
    --moon-lit:#dfeaf5; --moon-dark:#1c2129; --moon-glow:#9fd8ff4d;
    --moon-bloom:#8fd0ff;
  }
}
:root[data-theme="dark"] {
  --bg:#14161a; --panel:#1b1e24; --ink:#eceae6; --ink2:#b3aea7; --ink3:#8a847c;
  --rule:#2b2f37; --accent:#6fd3c6; --accent-soft:#6fd3c626;
  --pass:#67c28c; --warn:#e0b155; --fail:#f08a75; --na:#8a847c;
  --track:#2b2f37; --sky:#0d1017; --star:#cfe6ff;
  --moon-lit:#dfeaf5; --moon-dark:#1c2129; --moon-glow:#9fd8ff4d;
  --moon-bloom:#8fd0ff;
}
"""

MOON_GRID = 15
MOON_PX = 7


def moon_svg(progress: float, live: bool = False, cls: str = "moon") -> str:
    """Progress as a moon phase, one pixel at a time, lit on the real waxing
    terminator: a pixel at (x, y) on the unit disc is lit when
    x >= cos(pi * progress) * sqrt(1 - y^2). New at zero, full at the end.

    The glow is per pixel: a blurred copy of the lit squares sits under the
    crisp ones, so light bleeds from each square and pools where they crowd."""
    p = max(0.0, min(1.0, progress))
    k = math.cos(math.pi * p)
    n, px = MOON_GRID, MOON_PX
    size = n * px
    lit, dark = [], []
    for row in range(n):
        for col in range(n):
            x = (col + 0.5) / n * 2 - 1
            y = (row + 0.5) / n * 2 - 1
            if x * x + y * y > 1.0:
                continue
            (lit if x >= k * math.sqrt(max(0.0, 1 - y * y)) else dark).append((col * px, row * px))

    def draw(cells, klass, stagger):
        out = []
        for i, (cx, cy) in enumerate(cells):
            delay = f' style="animation-delay:{(i % 40) * 18}ms"' if stagger else ""
            out.append(f'<rect x="{cx}" y="{cy}" width="{px}" height="{px}" class="{klass}"{delay}/>')
        return "".join(out)

    lit_rects = draw(lit, "px-lit", True)
    pct = f"{p * 100:.0f}%"
    uid = f"bloom-{cls}"
    return (
        f'<svg viewBox="-10 -10 {size + 20} {size + 20}" class="{cls}{" glow" if live else ""}"'
        f' role="img" aria-label="progress {pct}">'
        f'<defs><filter id="{uid}" x="-60%" y="-60%" width="220%" height="220%">'
        f'<feGaussianBlur stdDeviation="3.2" result="soft"/>'
        f'<feGaussianBlur stdDeviation="1.1" result="tight"/>'
        f'<feMerge><feMergeNode in="soft"/><feMergeNode in="soft"/><feMergeNode in="tight"/></feMerge>'
        f'</filter></defs>'
        f'<g class="px-void">{draw(dark, "px-dark", False)}</g>'
        f'<g class="bloom" filter="url(#{uid})">{lit_rects}</g>'
        f'<g class="crisp">{lit_rects}</g>'
        f"</svg>"
    )


MOON_CSS = """
.moon, .moon-sm { flex:none; }
.moon { width:140px; height:140px; }
.moon-sm { width:56px; height:56px; }
.moon .px-void, .moon .crisp, .moon-sm .px-void, .moon-sm .crisp { shape-rendering:crispEdges; }
.moon .px-dark, .moon-sm .px-dark { fill:var(--moon-dark); }
.moon .px-lit, .moon-sm .px-lit { fill:var(--moon-lit); animation:litup .5s steps(3) both; }
.moon .bloom, .moon-sm .bloom { opacity:.85; }
.moon .bloom .px-lit, .moon-sm .bloom .px-lit { fill:var(--moon-bloom); }
.moon.glow .bloom, .moon-sm.glow .bloom { animation:breathe 3.6s ease-in-out infinite; }
@keyframes litup { from { opacity:0; } to { opacity:1; } }
@keyframes breathe { 0%,100% { opacity:.62; } 50% { opacity:1; } }
@keyframes twinkle { 0%,100% { opacity:.12; transform:scale(.8); } 50% { opacity:.85; transform:scale(1); } }
.sky { position:absolute; inset:0; pointer-events:none; }
.sky i { position:absolute; border-radius:50%; background:var(--star);
         animation:twinkle 4s ease-in-out infinite; }
"""

REDUCED_MOTION = """
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation:none !important; transition:none !important; }
  .px-lit { opacity:1; }
}
"""


@lru_cache(maxsize=8)
def stars(seed: int = 7, count: int = 44) -> str:
    """A deterministic starfield, so the sky does not jump when a page reloads."""
    import random

    rng = random.Random(seed)
    out = []
    for _ in range(count):
        out.append(
            f'<i style="left:{rng.uniform(0, 100):.2f}%;top:{rng.uniform(0, 100):.2f}%;'
            f'width:{rng.choice([1, 1, 1, 2])}px;height:{rng.choice([1, 1, 1, 2])}px;'
            f'animation-duration:{rng.uniform(2.4, 6.5):.2f}s;animation-delay:{rng.uniform(0, 5):.2f}s"></i>'
        )
    return f'<div class="sky" aria-hidden="true">{"".join(out)}</div>'


@lru_cache(maxsize=1)
def base_css() -> str:
    """Font, tokens, the moon and the motion guard. Everything a page needs
    before its own layout rules.

    Cached: the font alone is about 39 KB of base64 and none of this varies, so
    rebuilding it per request made every page render cost real CPU."""
    return font_css() + TOKENS + MOON_CSS + REDUCED_MOTION
