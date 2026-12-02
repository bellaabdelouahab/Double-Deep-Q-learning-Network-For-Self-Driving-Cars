"""A small widget kit on pyglet shapes and labels.

Sizes are written in logical points and multiplied by the UI scale. Each widget keeps its own
rectangle in window pixels, so drawing and hit-testing use the same numbers. Layout and events
work without a window (that's how the tests run); shapes only exist after `build`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

PAD, GAP, ROW, FONT = 8, 6, 24, 10  # points
TEXT = (225, 226, 230, 255)
DIM = (150, 153, 160, 255)
PANEL = (26, 28, 33, 235)
FACE = (56, 60, 68, 255)
ACCENT = (70, 135, 220, 255)


@dataclass
class Rect:
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h


def text_width(text: str, ui: float) -> float:
    # an estimate, good enough for layout and it needs no font loaded
    return len(text) * FONT * 0.62 * ui


class Widget:
    interactive = False

    def __init__(self) -> None:
        self.rect = Rect()
        self.ui = 1.0
        self.batch: Any = None
        self.group: Any = None
        self.shapes: list[Any] = []

    def children(self) -> Sequence[Widget]:
        return ()

    def walk(self) -> Iterator[Widget]:
        yield self
        for child in self.children():
            yield from child.walk()

    def measure(self, ui: float) -> tuple[float, float]:
        """Preferred (width, height) in pixels."""
        return 0.0, ROW * ui

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        self.rect, self.ui = Rect(x, y, w, h), ui
        self.refresh()

    def hit(self, x: float, y: float) -> Widget | None:
        """The deepest interactive widget under (x, y)."""
        if not self.rect.contains(x, y):
            return None
        for child in self.children():
            found = child.hit(x, y)
            if found is not None:
                return found
        return self if self.interactive else None

    def press(self, x: float, y: float) -> None: ...

    def drag(self, x: float, y: float) -> None: ...

    # --- drawing ---

    def build(self, batch: Any, group: Any) -> None:
        self.delete()
        self.batch, self.group = batch, group
        self.make()
        for child in self.children():
            child.build(batch, group)
        self.refresh()

    def make(self) -> None:
        """Create this widget's shapes (called by build)."""

    def refresh(self) -> None:
        """Move and restyle the shapes to match rect and state."""

    def delete(self) -> None:
        for shape in self.shapes:
            shape.delete()
        self.shapes = []
        for child in self.children():
            child.delete()

    @property
    def built(self) -> bool:
        return bool(self.shapes)

    def _rect(self, color: tuple[int, int, int, int], order: int = 0) -> Any:
        from pyglet import graphics, shapes

        shape = shapes.Rectangle(
            0, 0, 1, 1, color=color, batch=self.batch, group=graphics.Group(order, self.group)
        )
        self.shapes.append(shape)
        return shape

    def _label(
        self, color: tuple[int, int, int, int] = TEXT, bold: bool = False, multiline: bool = False
    ) -> Any:
        from pyglet import graphics, text

        label = text.Label(
            "",
            multiline=multiline,
            width=10_000 if multiline else None,
            font_size=FONT * self.ui,
            dpi=96,  # sizes are ours to scale, not the platform's
            weight="bold" if bold else "normal",
            color=color,
            anchor_y="center",
            batch=self.batch,
            group=graphics.Group(2, self.group),
        )
        self.shapes.append(label)
        return label


def _fit(shape: Any, r: Rect, inset: float = 0.0) -> None:
    shape.x, shape.y = r.x + inset, r.y + inset
    shape.width, shape.height = max(r.w - 2 * inset, 0), max(r.h - 2 * inset, 0)


class Label(Widget):
    def __init__(self, text: str, color: tuple[int, int, int, int] = TEXT, bold: bool = False):
        super().__init__()
        self._text, self.color, self.bold = text, color, bold

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        if value != self._text:
            self._text = value
            if self.built:
                self.shapes[0].text = value

    def measure(self, ui: float) -> tuple[float, float]:
        lines = self._text.split("\n")
        return max(text_width(line, ui) for line in lines), ROW * ui * len(
            lines
        ) * 0.8 + 0.2 * ROW * ui

    def make(self) -> None:
        label = self._label(self.color, self.bold, multiline="\n" in self._text)
        label.text = self._text

    def refresh(self) -> None:
        if self.built:
            label, r = self.shapes[0], self.rect
            label.font_size = FONT * self.ui
            if label.multiline:
                label.anchor_y, label.y = "top", r.y + r.h - 0.1 * ROW * self.ui
            else:
                label.y = r.y + r.h / 2
            label.x = r.x


class Button(Widget):
    interactive = True

    def __init__(self, text: str, on_click: Callable[[], None] | None = None) -> None:
        super().__init__()
        self.text, self.on_click = text, on_click
        self.active = False  # drawn highlighted, e.g. the open tab

    def measure(self, ui: float) -> tuple[float, float]:
        return text_width(self.text, ui) + 2 * PAD * ui, ROW * ui

    def press(self, x: float, y: float) -> None:
        if self.on_click is not None:
            self.on_click()
        self.refresh()

    def caption(self) -> str:
        return self.text

    def make(self) -> None:
        self._rect(FACE)
        self._label()

    def refresh(self) -> None:
        if self.built:
            face, label = self.shapes
            _fit(face, self.rect)
            face.color = ACCENT if self.active else FACE
            label.text = self.caption()
            label.font_size = FONT * self.ui
            label.anchor_x = "center"
            label.position = (self.rect.x + self.rect.w / 2, self.rect.y + self.rect.h / 2, 0)


class Cycle(Button):
    """A button that steps through a list of choices: "Speed: 4x"."""

    def __init__(
        self,
        text: str,
        options: Sequence[str],
        index: int = 0,
        on_change: Callable[[int], None] | None = None,
    ) -> None:
        super().__init__(text)
        self.options, self.index, self.on_change = list(options), index, on_change

    def measure(self, ui: float) -> tuple[float, float]:
        longest = max(self.options, key=len)
        return text_width(f"{self.text}: {longest}", ui) + 2 * PAD * ui, ROW * ui

    def caption(self) -> str:
        return f"{self.text}: {self.options[self.index]}"

    def press(self, x: float, y: float) -> None:
        self.index = (self.index + 1) % len(self.options)
        if self.on_change is not None:
            self.on_change(self.index)
        self.refresh()


class Toggle(Widget):
    interactive = True

    def __init__(
        self, text: str, value: bool = False, on_change: Callable[[bool], None] | None = None
    ) -> None:
        super().__init__()
        self.text, self.value, self.on_change = text, value, on_change

    def measure(self, ui: float) -> tuple[float, float]:
        return ROW * ui + text_width(self.text, ui), ROW * ui

    def press(self, x: float, y: float) -> None:
        self.value = not self.value
        if self.on_change is not None:
            self.on_change(self.value)
        self.refresh()

    def make(self) -> None:
        self._rect(FACE)
        self._rect(ACCENT, order=1)
        self._label()

    def refresh(self) -> None:
        if self.built:
            box, tick, label = self.shapes
            r, size = self.rect, 0.65 * ROW * self.ui
            square = Rect(r.x, r.y + (r.h - size) / 2, size, size)
            _fit(box, square)
            _fit(tick, square, inset=size * 0.22)
            tick.visible = self.value
            label.text, label.font_size = self.text, FONT * self.ui
            label.position = (r.x + size + PAD * self.ui, r.y + r.h / 2, 0)


class Slider(Widget):
    """Name and value on the left, the bar on the right. Click or drag anywhere on the bar."""

    interactive = True

    def __init__(
        self,
        text: str,
        lo: float,
        hi: float,
        value: float,
        on_change: Callable[[float], None] | None = None,
        fmt: str = "{:.2f}",
        step: float = 0.0,
    ) -> None:
        super().__init__()
        self.text, self.lo, self.hi, self.fmt, self.step = text, lo, hi, fmt, step
        self.value, self.on_change = value, on_change

    def measure(self, ui: float) -> tuple[float, float]:
        return 2 * text_width(f"{self.text} {self.fmt.format(self.hi)}", ui), ROW * ui

    def bar(self) -> Rect:
        r = self.rect
        return Rect(r.x + r.w * 0.5, r.y, r.w * 0.5, r.h)

    def press(self, x: float, y: float) -> None:
        self.drag(x, y)

    def drag(self, x: float, y: float) -> None:
        bar = self.bar()
        t = min(max((x - bar.x) / max(bar.w, 1e-9), 0.0), 1.0)
        value = self.lo + t * (self.hi - self.lo)
        if self.step:
            value = self.lo + round((value - self.lo) / self.step) * self.step
        if value != self.value:
            self.value = value
            if self.on_change is not None:
                self.on_change(value)
        self.refresh()

    def make(self) -> None:
        self._rect(FACE)
        self._rect(ACCENT, order=1)
        self._label()

    def refresh(self) -> None:
        if self.built:
            track, fill, label = self.shapes
            bar, thick = self.bar(), 0.3 * ROW * self.ui
            line = Rect(bar.x, bar.y + (bar.h - thick) / 2, bar.w, thick)
            _fit(track, line)
            t = (self.value - self.lo) / ((self.hi - self.lo) or 1)
            _fit(fill, Rect(line.x, line.y, line.w * t, line.h))
            label.text = f"{self.text}  {self.fmt.format(self.value)}"
            label.font_size = FONT * self.ui
            label.position = (self.rect.x, self.rect.y + self.rect.h / 2, 0)


class Column(Widget):
    """Children stacked top to bottom, each as wide as the column."""

    def __init__(self, *children: Widget, gap: float = GAP) -> None:
        super().__init__()
        self.items, self.gap = list(children), gap

    def children(self) -> Sequence[Widget]:
        return self.items

    def measure(self, ui: float) -> tuple[float, float]:
        sizes = [c.measure(ui) for c in self.items]
        gaps = self.gap * ui * max(len(sizes) - 1, 0)
        return max((w for w, _ in sizes), default=0), sum(h for _, h in sizes) + gaps

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        top = y + h
        for child in self.items:
            ch = child.measure(ui)[1]
            top -= ch
            child.place(x, top, w, ch, ui)
            top -= self.gap * ui


class Row(Widget):
    """Children side by side, sharing the width in proportion to their preferred widths."""

    def __init__(self, *children: Widget, gap: float = GAP) -> None:
        super().__init__()
        self.items, self.gap = list(children), gap

    def children(self) -> Sequence[Widget]:
        return self.items

    def measure(self, ui: float) -> tuple[float, float]:
        sizes = [c.measure(ui) for c in self.items]
        gaps = self.gap * ui * max(len(sizes) - 1, 0)
        return sum(w for w, _ in sizes) + gaps, max((h for _, h in sizes), default=0)

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        widths = [c.measure(ui)[0] for c in self.items]
        free = w - self.gap * ui * max(len(widths) - 1, 0)
        total = sum(widths) or 1
        for child, cw in zip(self.items, widths, strict=True):
            share = free * cw / total
            child.place(x, y, share, h, ui)
            x += share + self.gap * ui


class Panel(Widget):
    """A titled box around one child."""

    def __init__(self, title: str, body: Widget) -> None:
        super().__init__()
        self.title, self.body = Label(title, DIM, bold=True), body

    def children(self) -> Sequence[Widget]:
        return (self.title, self.body)

    def measure(self, ui: float) -> tuple[float, float]:
        tw, th = self.title.measure(ui)
        bw, bh = self.body.measure(ui)
        return max(tw, bw) + 2 * PAD * ui, th + bh + (2 * PAD + GAP) * ui

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        pad, th = PAD * ui, self.title.measure(ui)[1]
        self.title.place(x + pad, y + h - pad - th, w - 2 * pad, th, ui)
        self.body.place(x + pad, y + pad, w - 2 * pad, h - th - 2 * pad - GAP * ui, ui)

    def hit(self, x: float, y: float) -> Widget | None:
        # the panel swallows clicks on its background, so they don't reach the world behind
        found = super().hit(x, y)
        return found if found is not None else (self if self.rect.contains(x, y) else None)

    def make(self) -> None:
        self._rect(PANEL)

    def refresh(self) -> None:
        if self.built:
            _fit(self.shapes[0], self.rect)


class Box(Widget):
    """A plain background behind one child, with padding."""

    def __init__(self, body: Widget, color: tuple[int, int, int, int] = PANEL) -> None:
        super().__init__()
        self.body, self.color = body, color

    def children(self) -> Sequence[Widget]:
        return (self.body,)

    def measure(self, ui: float) -> tuple[float, float]:
        w, h = self.body.measure(ui)
        return w + 2 * PAD * ui, h + 2 * PAD * ui

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        pad = PAD * ui
        self.body.place(x + pad, y + pad, w - 2 * pad, h - 2 * pad, ui)

    def hit(self, x: float, y: float) -> Widget | None:
        found = super().hit(x, y)
        return found if found is not None else (self if self.rect.contains(x, y) else None)

    def make(self) -> None:
        self._rect(self.color)

    def refresh(self) -> None:
        if self.built:
            _fit(self.shapes[0], self.rect)
