import pytest

from sdc.ui.input import InputRouter
from sdc.ui.menu import KEY_1, KEY_ESCAPE, BottomMenu, Tab
from sdc.ui.widgets import ROW, Button, Column, Cycle, Label, Rect, Row, Slider, Toggle


def test_rect_contains_its_edges_once():
    r = Rect(10, 20, 30, 40)
    assert r.contains(10, 20) and r.contains(39.9, 59.9)
    assert not r.contains(40, 30) and not r.contains(20, 60)


def test_column_stacks_top_down_and_scales():
    a, b = Button("a"), Button("b")
    col = Column(a, b, gap=10)
    for ui in (1.0, 2.0):
        _, h = col.measure(ui)
        assert h == pytest.approx((2 * ROW + 10) * ui)
        col.place(0, 0, 200, h, ui)
        assert a.rect.y > b.rect.y  # first child on top (y is up)
        assert a.rect.w == b.rect.w == 200
        assert b.rect.y == 0 and a.rect.y + a.rect.h == pytest.approx(h)


def test_row_shares_width_and_hit_finds_the_child():
    clicks = []
    a, b = (
        Button("short", lambda: clicks.append("a")),
        Button("much longer", lambda: clicks.append("b")),
    )
    row = Row(a, b, gap=0)
    row.place(0, 0, 300, ROW, 1.0)
    assert a.rect.w < b.rect.w
    assert a.rect.w + b.rect.w == pytest.approx(300)
    assert row.hit(1, 1) is a and row.hit(299, 1) is b
    assert row.hit(1, ROW + 1) is None
    row.hit(299, 1).press(299, 1)
    assert clicks == ["b"]
    assert Column(Label("text")).hit(1, 1) is None  # labels don't take clicks


def test_toggle_cycle_and_slider():
    seen = []
    t = Toggle("x", on_change=seen.append)
    t.press(0, 0)
    t.press(0, 0)
    assert seen == [True, False]

    c = Cycle("Speed", ["1x", "4x", "max"], on_change=seen.append)
    for _ in range(3):
        c.press(0, 0)
    assert seen[-3:] == [1, 2, 0] and c.caption().startswith("Speed: 1x")

    s = Slider("crash", 0.0, 20.0, 10.0, seen.append, step=0.5)
    s.place(0, 0, 200, ROW, 1.0)
    bar = s.bar()
    assert bar.x >= 100 and bar.x + bar.w <= 200  # the right half, knob room at both ends
    before = len(seen)
    s.press(bar.x + bar.w / 2, 5)  # the middle is the value it already has: nothing reported
    assert s.value == 10.0 and len(seen) == before
    s.drag(bar.x + bar.w * 0.75, 5)
    assert s.value == 15.0 and seen[-1] == 15.0
    s.drag(-50, 5)  # dragging past the end clamps
    assert s.value == 0.0
    s.drag(1e6, 5)
    assert s.value == 20.0


def test_router_order_and_mouse_capture():
    log = []

    class Layer:
        def __init__(self, name, takes):
            self.name, self.takes = name, takes

        def on_mouse_press(self, *args):
            log.append((self.name, "press"))
            return self.takes

        def on_mouse_drag(self, *args):
            log.append((self.name, "drag"))

        def on_mouse_release(self, *args):
            log.append((self.name, "release"))

    class Keys:
        def on_key_press(self, symbol, mods):
            log.append(("keys", symbol))
            return True

    router = InputRouter(Layer("menu", False), Layer("camera", True), Keys())
    assert router.dispatch("on_mouse_press", 0, 0, 1, 0)
    router.dispatch("on_mouse_drag", 5, 5, 5, 5, 1, 0)
    router.dispatch("on_mouse_release", 5, 5, 1, 0)
    # the menu passed, the camera took the press and got the drag and release that followed
    assert log == [
        ("menu", "press"),
        ("camera", "press"),
        ("camera", "drag"),
        ("camera", "release"),
    ]
    assert router.dispatch("on_key_press", 42, 0) and log[-1] == ("keys", 42)
    assert not router.dispatch("on_text", "a")  # nobody handles it


def make_menu():
    hits = []
    tabs = [Tab(name, Column(Button(name, lambda n=name: hits.append(n)))) for name in "ABC"]
    menu = BottomMenu(tabs)
    menu.layout(800, 600, 1.0)
    return menu, hits


def test_menu_keys_open_one_panel_at_a_time():
    menu, _ = make_menu()
    assert menu.on_key_press(KEY_1 + 1, 0) and menu.open == 1
    assert menu.buttons[1].active and not menu.buttons[0].active
    menu.on_key_press(KEY_1, 0)
    assert menu.open == 0  # switching closes the other
    menu.on_key_press(KEY_1, 0)
    assert menu.open is None  # the same key closes it
    assert not menu.on_key_press(KEY_1 + 3, 0)  # only as many keys as tabs
    menu.on_key_press(KEY_1 + 2, 0)
    assert menu.on_key_press(KEY_ESCAPE, 0) and menu.open is None
    assert not menu.on_key_press(KEY_ESCAPE, 0)  # nothing open: Esc is someone else's


def test_menu_clicks():
    menu, hits = make_menu()
    tab = menu.buttons[2].rect
    assert menu.on_mouse_press(tab.x + 1, tab.y + 1, 1, 0) and menu.open == 2
    panel = menu.panel
    assert panel is not None and panel.rect.y >= menu.height()  # above the bar
    inner = panel.body.items[0].rect
    assert menu.on_mouse_press(inner.x + 1, inner.y + 1, 1, 0) and hits == ["C"]
    assert menu.on_mouse_press(panel.rect.x + 1, panel.rect.y + 1, 1, 0)  # panel background
    assert menu.open == 2
    assert menu.on_mouse_press(790, 590, 1, 0) and menu.open is None  # outside closes it
    assert not menu.on_mouse_press(790, 590, 1, 0)  # and now the world gets the click


def test_panel_stays_inside_a_small_window():
    menu, _ = make_menu()
    menu.layout(200, 150, 2.0)
    menu.toggle(2)
    r = menu.panel.rect
    assert r.x >= 0 and r.x + r.w <= 200
