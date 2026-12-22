"""The two charts of the benchmark, as standalone SVG files: no plotting library, and GitHub shows them as they are."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape

from edrift.bench.measures import Band
from edrift.bench.score import Interval

INK, MUTED, GRID, BLUE, GREY, PAPER = "#1f2328", "#59636e", "#e4e7eb", "#2a6fbb", "#8b949e", "#ffffff"
FONT = "font-family='-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"


def _text(x: float, y: float, words: str, size: int = 12, color: str = MUTED, anchor: str = "start") -> str:
    return (
        f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{color}' text-anchor='{anchor}'>{escape(words)}</text>"
    )


def _line(x1: float, y1: float, x2: float, y2: float, color: str = GRID, more: str = "") -> str:
    return f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{color}' {more}/>"


def _page(width: float, height: float, title: str, body: Sequence[str]) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width:.0f} {height:.0f}' width='{width:.0f}' "
        f"height='{height:.0f}' role='img' {FONT}><title>{escape(title)}</title>"
        f"<rect width='100%' height='100%' fill='{PAPER}'/>{_text(20, 28, title, 15, INK)}{''.join(body)}</svg>\n"
    )


def reliability_chart(bands: Mapping[str, Sequence[Band]], title: str) -> str:
    """One panel per candidate. On the dashed line, a stated confidence is right as often as it says; below it, the
    candidate is overconfident. The number of cases is written by each point: few cases, little weight."""
    side, gap, top = 220.0, 60.0, 100.0
    body = []
    for k, (name, rows) in enumerate(bands.items()):
        x0, y0 = 60 + k * (side + gap), top + side

        def at(p: float, y: float, x0: float = x0, y0: float = y0) -> tuple[float, float]:
            return x0 + p * side, y0 - y * side

        body.append(_text(x0, top - 26, name, 13, INK))
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            body.append(_line(x0, at(0, t)[1], x0 + side, at(0, t)[1]))
            body.append(_text(at(t, 0)[0], y0 + 16, f"{t:.0%}", 11, anchor="middle"))
            if k == 0:
                body.append(_text(x0 - 8, at(0, t)[1] + 4, f"{t:.0%}", 11, anchor="end"))
        body.append(_line(*at(0, 0), *at(1, 1), GREY, "stroke-dasharray='4 4'"))
        points = [(*at(b.confidence, b.right), b) for b in rows]
        for x, y, b in points:
            body.append(
                f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4.5' fill='{BLUE}' stroke='{PAPER}' stroke-width='2'>"
                f"<title>{b.cases} cases, said {b.confidence:.0%}, right {b.right:.0%}</title></circle>"
            )
            body.append(_text(x, y + (18 if 0.1 < b.right < b.confidence else -9), str(b.cases), 11, INK, "middle"))
        body.append(_text(x0 + side / 2, y0 + 36, "stated confidence", 12, anchor="middle"))
    body.append(_text(20, 48, "share right, by stated confidence; the numbers count the cases", 12))
    return _page(max(440, 60 + len(bands) * (side + gap)), top + side + 56, title, body)


@dataclass(frozen=True)
class Point:
    name: str
    cost_usd: float
    top1: Interval
    model: bool
    """whether it calls a language model"""


def cost_chart(points: Sequence[Point], title: str) -> str:
    """One row per candidate, the most accurate first: accuracy with its 95 % interval, and cost of an investigation."""
    names, wide, bars, top, step = 130.0, 340.0, 170.0, 104.0, 30.0
    second = names + wide + 50
    most = max((p.cost_usd for p in points), default=0.0) or 1.0
    bottom = top + step * len(points)

    def at(share: float) -> float:
        return names + share * wide

    body = [_text(20, 48, "blue calls a language model, grey does not"),
            _text(names, top - 16, "right first cause, with its 95 % interval", 12, INK),
            _text(second, top - 16, "USD per investigation", 12, INK)]  # fmt: skip
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        body += [_line(at(t), top, at(t), bottom), _text(at(t), bottom + 16, f"{t:.0%}", 11, anchor="middle")]
    for k, p in enumerate(sorted(points, key=lambda p: (-p.top1.estimate, p.cost_usd))):
        y, color, bar = top + step * (k + 0.5), BLUE if p.model else GREY, p.cost_usd / most * bars
        body += [
            _text(names - 14, y + 4, p.name, 12, INK, "end"),
            _line(at(p.top1.low), y, at(p.top1.high), y, color, "stroke-width='2' opacity='0.45'"),
            f"<circle cx='{at(p.top1.estimate):.1f}' cy='{y:.1f}' r='5' fill='{color}' stroke='{PAPER}' "
            "stroke-width='2'/>",
            _text(at(p.top1.estimate), y - 8, f"{p.top1.estimate:.0%}", 11, INK, "middle"),
            f"<rect x='{second:.1f}' y='{y - 5:.1f}' width='{bar:.1f}' height='10' rx='2' fill='{color}'/>",
            _text(second + bar + 6, y + 4, f"{p.cost_usd:.3f}" if p.model else "none", 11, INK),
        ]
    return _page(second + bars + 60, bottom + 36, title, body)
