"""A small widget kit on pyglet shapes and labels.

Sizes are written in logical points and multiplied by the UI scale. Each widget keeps its own
rectangle in window pixels, so drawing and hit-testing use the same numbers. Layout and events
work without a window (that's how the tests run); shapes only exist after `build`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

PAD, GAP, ROW, FONT, RADIUS = 8, 6, 24, 10, 5  # points
Color = tuple[int, int, int, int]
TEXT: Color = (225, 226, 230, 255)
DIM: Color = (150, 153, 160, 255)
PANEL: Color = (24, 26, 31, 242)
EDGE: Color = (62, 66, 76, 255)  # thin outline around panels
FACE: Color = (52, 56, 64, 255)
HOVER: Color = (68, 73, 84, 255)
PRESS: Color = (40, 43, 50, 255)
ACCENT: Color = (70, 135, 220, 255)
ACCENT_HOVER: Color = (95, 155, 235, 255)
WARN: Color = (240, 140, 110, 255)
CLEAR: Color = (0, 0, 0, 0)


@dataclass
class Rect:
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h


def text_width(text: str, ui: float, size: float = FONT) -> float:
    # an estimate, good enough for layout and it needs no font loaded
    return len(text) * size * 0.62 * ui


class Widget:
    interactive = False

    def __init__(self) -> None:
        self.rect = Rect()
        self.ui = 1.0
        self.batch: Any = None
        self.group: Any = None
        self.shapes: list[Any] = []
        self.hovered = False
        self.pressed = False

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

    def set_state(self, hovered: bool | None = None, pressed: bool | None = None) -> None:
        """Hover and pressed look; the menu sets these from mouse events."""
        if hovered is not None:
            self.hovered = hovered
        if pressed is not None:
            self.pressed = pressed
        self.refresh()

    def face_color(self, base: Color = FACE) -> Color:
        if self.pressed:
            return PRESS
        return HOVER if self.hovered else base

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

    def _group(self, order: int) -> Any:
        from pyglet import graphics

        return graphics.Group(order, self.group)

    def _rect(self, color: Color, order: int = 0, radius: float = 0.0) -> Any:
        from pyglet import shapes

        if radius > 0:
            shape: Any = shapes.RoundedRectangle(
                0, 0, 4 * radius, 4 * radius, radius, color=color, batch=self.batch,
                group=self._group(order),
            )  # fmt: skip
        else:
            shape = shapes.Rectangle(
                0, 0, 1, 1, color=color, batch=self.batch, group=self._group(order)
            )
        self.shapes.append(shape)
        return shape

    def _circle(self, color: Color, order: int = 0) -> Any:
        from pyglet import shapes

        shape = shapes.Circle(0, 0, 1, color=color, batch=self.batch, group=self._group(order))
        self.shapes.append(shape)
        return shape

    def _label(
        self,
        color: Color = TEXT,
        bold: bool = False,
        multiline: bool = False,
        size: float = FONT,
    ) -> Any:
        from pyglet import text

        label = text.Label(
            "",
            multiline=multiline,
            width=10_000 if multiline else None,
            font_size=size * self.ui,
            dpi=96,  # sizes are ours to scale, not the platform's
            weight="bold" if bold else "normal",
            color=color,
            anchor_y="center",
            batch=self.batch,
            group=self._group(3),
        )
        self.shapes.append(label)
        return label


def _fit(shape: Any, r: Rect, inset: float = 0.0) -> None:
    shape.x, shape.y = r.x + inset, r.y + inset
    shape.width, shape.height = max(r.w - 2 * inset, 0), max(r.h - 2 * inset, 0)


class Label(Widget):
    def __init__(self, text: str, color: Color = TEXT, bold: bool = False, size: float = FONT):
        super().__init__()
        self._text, self._color, self.bold, self.size = text, color, bold, size

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        if value != self._text:
            self._text = value
            if self.built:
                self.shapes[0].text = value

    @property
    def color(self) -> Color:
        return self._color

    @color.setter
    def color(self, value: Color) -> None:
        self._color = value
        if self.built:
            self.shapes[0].color = value

    def measure(self, ui: float) -> tuple[float, float]:
        lines = self._text.split("\n")
        width = max(text_width(line, ui, self.size) for line in lines)
        return width, ROW * ui * (0.8 * len(lines) + 0.2) * self.size / FONT

    def make(self) -> None:
        label = self._label(self._color, self.bold, "\n" in self._text, self.size)
        label.text = self._text

    def refresh(self) -> None:
        if self.built:
            label, r = self.shapes[0], self.rect
            label.font_size = self.size * self.ui
            if label.multiline:
                label.anchor_y, label.y = "top", r.y + r.h - 0.1 * ROW * self.ui
            else:
                label.y = r.y + r.h / 2
            label.x = r.x


class Heading(Widget):
    """A small section title with a rule running to the right edge."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text.upper()

    def measure(self, ui: float) -> tuple[float, float]:
        return text_width(self.text, ui, FONT * 0.8) + 4 * PAD * ui, ROW * ui * 0.8

    def make(self) -> None:
        self._label(DIM, bold=True, size=FONT * 0.8)
        self._rect(EDGE)

    def refresh(self) -> None:
        if self.built:
            label, rule = self.shapes
            r, ui = self.rect, self.ui
            label.text, label.font_size = self.text, FONT * 0.8 * ui
            label.position = (r.x, r.y + r.h * 0.45, 0)
            start = r.x + text_width(self.text, ui, FONT * 0.8) + PAD * ui
            _fit(rule, Rect(start, r.y + r.h * 0.45, max(r.x + r.w - start, 0), max(ui, 1)))


class Button(Widget):
    interactive = True

    def __init__(self, text: str, on_click: Callable[[], None] | None = None) -> None:
        super().__init__()
        self.text, self.on_click = text, on_click
        self.active = False  # drawn highlighted, e.g. a primary action

    def measure(self, ui: float) -> tuple[float, float]:
        return text_width(self.text, ui) + 3 * PAD * ui, ROW * ui

    def press(self, x: float, y: float) -> None:
        if self.on_click is not None:
            self.on_click()
        self.refresh()

    def caption(self) -> str:
        return self.text

    def base_color(self) -> Color:
        if self.active:
            return ACCENT_HOVER if self.hovered and not self.pressed else ACCENT
        return self.face_color()

    def make(self) -> None:
        self._rect(self.base_color(), radius=RADIUS * self.ui)
        self._label()

    def refresh(self) -> None:
        if self.built:
            face, label = self.shapes[:2]
            _fit(face, self.rect)
            face.color = self.base_color()
            label.text = self.caption()
            label.font_size = FONT * self.ui
            label.anchor_x = "center"
            label.position = (self.rect.x + self.rect.w / 2, self.rect.y + self.rect.h / 2, 0)


class FlatButton(Button):
    """A button with no face until the mouse is over it, e.g. a panel's close button."""

    def base_color(self) -> Color:
        return self.face_color(CLEAR)


class TabButton(FlatButton):
    """A tab in the bottom menu: dim text, and an accent bar over the open one."""

    def make(self) -> None:
        super().make()
        self._rect(ACCENT, order=1, radius=0)

    def refresh(self) -> None:
        super().refresh()
        if self.built:
            _, label, bar = self.shapes
            label.color = TEXT if self.active or self.hovered else DIM
            r, thick = self.rect, 3 * self.ui
            _fit(bar, Rect(r.x + PAD * self.ui, r.y + r.h - thick, r.w - 2 * PAD * self.ui, thick))
            bar.visible = self.active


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
        return text_width(f"{self.text}: {longest}  >", ui) + 3 * PAD * ui, ROW * ui

    def caption(self) -> str:
        return f"{self.text}: {self.options[self.index]}  >"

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
        size = 0.7 * ROW * self.ui
        self._rect(FACE, radius=size * 0.25)
        self._rect(ACCENT, order=1, radius=size * 0.18)
        self._label()

    def refresh(self) -> None:
        if self.built:
            box, tick, label = self.shapes
            r, size = self.rect, 0.7 * ROW * self.ui
            square = Rect(r.x, r.y + (r.h - size) / 2, size, size)
            _fit(box, square)
            box.color = self.face_color()
            _fit(tick, square, inset=size * 0.2)
            tick.visible = self.value
            label.text, label.font_size = self.text, FONT * self.ui
            label.color = TEXT if self.value or self.hovered else DIM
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
        r, knob = self.rect, 0.3 * ROW * self.ui
        # the knob's centre can reach both ends without poking out of the widget
        return Rect(r.x + r.w * 0.5 + knob, r.y, r.w * 0.5 - 2 * knob, r.h)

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
        self._circle(TEXT, order=2)
        self._label()

    def refresh(self) -> None:
        if self.built:
            track, fill, knob, label = self.shapes
            bar, thick = self.bar(), 0.18 * ROW * self.ui
            line = Rect(bar.x, bar.y + (bar.h - thick) / 2, bar.w, thick)
            _fit(track, line)
            t = (self.value - self.lo) / ((self.hi - self.lo) or 1)
            _fit(fill, Rect(line.x, line.y, line.w * t, line.h))
            grow = 1.2 if self.hovered or self.pressed else 1.0
            knob.radius = 0.28 * ROW * self.ui * grow
            knob.position = (line.x + line.w * t, line.y + line.h / 2)
            knob.color = TEXT if self.hovered or self.pressed else (200, 202, 208, 255)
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
    """Children side by side. With `stretch`, they share the width in proportion to their
    preferred widths; without, each keeps its preferred width, packed from the left."""

    def __init__(self, *children: Widget, gap: float = GAP, stretch: bool = True) -> None:
        super().__init__()
        self.items, self.gap, self.stretch = list(children), gap, stretch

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
        scale = free / total if self.stretch else 1.0
        for child, cw in zip(self.items, widths, strict=True):
            child.place(x, y, cw * scale, h, ui)
            x += cw * scale + self.gap * ui


class Panel(Widget):
    """A titled, rounded box around one child, with a close button when given `on_close`."""

    def __init__(
        self, title: str, body: Widget, on_close: Callable[[], None] | None = None
    ) -> None:
        super().__init__()
        self.title, self.body = Label(title, TEXT, bold=True, size=FONT * 1.1), body
        self.close = FlatButton("x", on_close) if on_close is not None else None

    def children(self) -> Sequence[Widget]:
        return (self.title, self.body) + ((self.close,) if self.close is not None else ())

    def measure(self, ui: float) -> tuple[float, float]:
        tw, th = self.title.measure(ui)
        bw, bh = self.body.measure(ui)
        return max(tw + ROW * ui, bw) + 3 * PAD * ui, th + bh + (3 * PAD + GAP) * ui

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        pad, th = 1.5 * PAD * ui, self.title.measure(ui)[1]
        top = y + h - pad - th
        self.title.place(x + pad, top, w - 2 * pad - ROW * ui, th, ui)
        if self.close is not None:
            size = ROW * ui
            self.close.place(
                x + w - pad - size + PAD * ui / 2, top + (th - size) / 2, size, size, ui
            )
        self.body.place(x + pad, y + pad, w - 2 * pad, h - th - 2 * pad - GAP * ui, ui)

    def hit(self, x: float, y: float) -> Widget | None:
        # the panel swallows clicks on its background, so they don't reach the world behind
        found = super().hit(x, y)
        return found if found is not None else (self if self.rect.contains(x, y) else None)

    def make(self) -> None:
        radius = RADIUS * 1.6 * self.ui
        # backgrounds go below every widget (orders are shared across the whole UI batch)
        self._rect(EDGE, order=-2, radius=radius + self.ui)
        self._rect(PANEL, order=-1, radius=radius)

    def refresh(self) -> None:
        if self.built:
            edge, face = self.shapes
            _fit(edge, self.rect)
            _fit(face, self.rect, inset=max(self.ui, 1))


class Box(Widget):
    """A plain background behind one child, with padding."""

    def __init__(self, body: Widget, color: Color = PANEL, radius: float = 0.0) -> None:
        super().__init__()
        self.body, self.color, self.radius = body, color, radius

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
        self._rect(self.color, order=-1, radius=self.radius * self.ui)

    def refresh(self) -> None:
        if self.built:
            _fit(self.shapes[0], self.rect)
