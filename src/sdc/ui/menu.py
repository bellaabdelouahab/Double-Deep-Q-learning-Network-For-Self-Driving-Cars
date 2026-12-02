"""The bottom menu: a row of tabs, each opening its panel above it (design 12.3).

One panel is open at a time. Number keys 1..n toggle the panels; Esc or a click outside closes
the open one. It's an input layer (see ui/input.py) and doesn't import pyglet's window, so it
can be tested without a display.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from sdc.ui.widgets import GAP, PAD, Box, Button, Panel, Row, Widget

KEY_1, KEY_ESCAPE = 0x31, 0xFF1B  # pyglet.window.key._1 and ESCAPE
PANEL_MIN_WIDTH = 280  # points


@dataclass
class Tab:
    name: str
    body: Widget
    update: Callable[[], None] | None = None  # called every frame while the panel is open


class BottomMenu:
    def __init__(self, tabs: list[Tab]) -> None:
        self.tabs = tabs
        self.buttons = [
            Button(f"{i + 1} {t.name}", partial(self.toggle, i)) for i, t in enumerate(tabs)
        ]
        self.bar = Box(Row(*self.buttons))
        self.panels = [Panel(t.name, t.body) for t in tabs]
        self.open: int | None = None
        self.pressed: Widget | None = None
        self.size, self.ui = (0.0, 0.0), 1.0
        self.batch: Any = None
        self.group: Any = None

    @property
    def panel(self) -> Panel | None:
        return None if self.open is None else self.panels[self.open]

    def toggle(self, index: int) -> None:
        if self.panel is not None:
            self.panel.delete()
        self.open = None if self.open == index else index
        for i, button in enumerate(self.buttons):
            button.active = i == self.open
            button.refresh()
        self.layout(*self.size, self.ui)
        if self.panel is not None and self.batch is not None:
            self.panel.build(self.batch, self.group)

    def close(self) -> None:
        if self.open is not None:
            self.toggle(self.open)

    def height(self) -> float:
        return self.bar.measure(self.ui)[1]

    def layout(self, width: float, height: float, ui: float) -> None:
        self.size, self.ui = (width, height), ui
        bar_h = self.bar.measure(ui)[1]
        self.bar.place(0, 0, width, bar_h, ui)
        panel = self.panel
        if panel is None:
            return
        w, h = panel.measure(ui)
        w = min(max(w, PANEL_MIN_WIDTH * ui), width - 2 * PAD * ui)
        h = min(h, height - bar_h - 2 * GAP * ui)
        tab = self.buttons[self.open or 0].rect
        x = min(max(tab.x, PAD * ui), width - w - PAD * ui)
        panel.place(x, bar_h + GAP * ui, w, h, ui)

    def build(self, batch: Any, group: Any) -> None:
        self.batch, self.group = batch, group
        self.bar.build(batch, group)
        if self.panel is not None:
            self.panel.build(batch, group)

    def update(self) -> None:
        if self.open is not None and (update := self.tabs[self.open].update) is not None:
            update()

    # --- input layer ---

    def on_key_press(self, symbol: int, modifiers: int) -> bool:
        if KEY_1 <= symbol < KEY_1 + len(self.tabs):
            self.toggle(symbol - KEY_1)
            return True
        if symbol == KEY_ESCAPE and self.open is not None:
            self.close()
            return True
        return False

    def on_mouse_press(self, x: float, y: float, button: int, modifiers: int) -> bool:
        panel = self.panel
        for area in (self.bar, panel):
            if area is not None and area.rect.contains(x, y):
                self.pressed = area.hit(x, y)
                if self.pressed is not None:
                    self.pressed.press(x, y)
                return True
        if panel is not None:  # a click outside closes the panel, and that's all it does
            self.close()
            return True
        return False

    def on_mouse_drag(self, x: float, y: float, *_: Any) -> None:
        if self.pressed is not None:
            self.pressed.drag(x, y)

    def on_mouse_release(self, *_: Any) -> None:
        self.pressed = None
