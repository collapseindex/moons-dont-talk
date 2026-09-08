"""Small local pixel decorations, independent of measured run progress."""

from .theme import moon_svg

PIXEL_STAR = ('<svg viewBox="0 0 7 7" focusable="false" shape-rendering="crispEdges">'
              '<path d="M3 0h1v3h3v1H4v3H3V4H0V3h3Z" fill="currentColor"/></svg>')

_SCENES = {
    "check": '<g class="art-paper"><path d="M24 12h32v42H24Z"/><path class="art-detail" d="M30 22h18v3H30Zm0 9h14v3H30Zm0 9h18v3H30Z"/></g><path class="art-scan" d="M18 16h44v3H18Z"/><path class="art-spark" d="M61 39h3v3h3v3h-3v3h-3v-3h-3v-3h3Z"/>',
    "prove": '<g class="art-rocket"><path d="M37 7h6v6h6v8h5v25H26V21h5v-8h6Z"/><path class="art-detail" d="M35 23h10v10H35ZM20 36h6v16H16v-8h4Zm34 0h6v8h4v8H54Z"/><path class="art-flame" d="M33 47h14v8h-4v7h-6v-7h-4Z"/></g>',
    "setup": '<g class="art-console"><path d="M17 18h46v34H17Z"/><path class="art-detail" d="M23 25h34v3H23Zm0 10h34v3H23Zm0 10h34v3H23Z"/><path class="art-knob knob-a" d="M28 22h5v9h-5Z"/><path class="art-knob knob-b" d="M47 32h5v9h-5Z"/><path class="art-knob knob-c" d="M35 42h5v9h-5Z"/></g>',
    "after": '<g class="art-receipt"><path d="M25 10h30v46h-5v-3h-5v3h-5v-3h-5v3h-5v-3h-5Z"/><path class="art-detail" d="M31 17h18v3H31Zm0 7h12v3H31Zm0 21h18v3H31Z"/><path class="art-stamp" d="M32 34h4v4h4v-4h4v-4h4v6h-4v4h-4v4h-4v-4h-4Z"/></g>',
    "library": '<path class="art-detail" d="M13 52h54v4H13ZM16 55h4v7h-4Zm44 0h4v7h-4Z"/><g class="art-books"><path d="M19 24h11v27H19Zm15-8h12v35H34Zm16 13h11v22H50Z"/><path class="art-detail" d="M22 30h5v3h-5Zm15-7h6v3h-6Zm16 12h5v3h-5Z"/></g><path class="art-spark" d="M58 9h3v4h4v3h-4v4h-3v-4h-4v-3h4Z"/>',
}


def feature_scene(kind: str) -> str:
    """Render an internal page-specific illustration with decorative motion."""
    return (f'<div class="feature-scene scene-{kind}" aria-hidden="true">'
            '<svg viewBox="0 0 80 70" focusable="false" shape-rendering="crispEdges">'
            f'{_SCENES[kind]}</svg><span class="scene-ground"></span></div>')


def scene_card(kind: str, title: str, note: str) -> str:
    """Pair internal static copy with a page-specific animated scene."""
    return (f'<div class="scene-card">{feature_scene(kind)}'
            f'<div><h2>{title}</h2><p>{note}</p></div></div>')


def pixel_scene(name: str, phase: float = 0.65) -> str:
    """Render a decorative stepped moon and pixel stars.

    Args:
        name: Internal unique scene name, never user input.
        phase: Decorative moon phase, not a run metric.
    """
    return (f'<div class="pixel-scene pixel-{name}" aria-hidden="true">'
            f'<div class="pixel-float">{moon_svg(phase, False, "pixel-moon-" + name)}</div>'
            f'<span class="pixel-spark spark-a">{PIXEL_STAR}</span>'
            f'<span class="pixel-spark spark-b">{PIXEL_STAR}</span>'
            f'<span class="pixel-spark spark-c">{PIXEL_STAR}</span></div>')
