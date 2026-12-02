"""Routes key and mouse events through layers, first come first served (design 12.4).

The order is: focused text field, open panel, active tool, camera, global shortcuts. A layer
handles an event by returning True from the matching method (`on_key_press`, `on_mouse_press`,
...); layers without the method are skipped. Whoever takes a mouse press also gets the drags
and the release that follow, so a slider keeps tracking even when the mouse leaves it.
"""

from __future__ import annotations

from typing import Any

MOUSE_FOLLOW = ("on_mouse_drag", "on_mouse_release")


class InputRouter:
    def __init__(self, *layers: Any) -> None:
        self.layers = list(layers)
        self.captured: Any = None

    def dispatch(self, event: str, *args: Any) -> bool:
        if event in MOUSE_FOLLOW and self.captured is not None:
            layer = self.captured
            if event == "on_mouse_release":
                self.captured = None
            handler = getattr(layer, event, None)
            if handler is not None:
                handler(*args)
            return True
        for layer in self.layers:
            handler = getattr(layer, event, None)
            if handler is not None and handler(*args):
                if event == "on_mouse_press":
                    self.captured = layer
                return True
        return False
