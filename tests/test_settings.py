from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import pytest

from sdc.settings import Migrations, Settings, SettingsError


class Mode(enum.Enum):
    GRIP = "grip"
    DRIFT = "drift"


@dataclass(frozen=True)
class Tyre(Settings):
    mu: float = 1.0
    b: float = 7.0


@dataclass(frozen=True)
class Car(Settings):
    SCHEMA: ClassVar[int] = 3
    MIGRATIONS: ClassVar[Migrations] = {
        1: lambda d: {**{k: v for k, v in d.items() if k != "len"}, "length": d["len"]},
        2: lambda d: {**d, "mode": "grip"},
    }

    name: str
    length: float = 0.55
    beams: int = 32
    drift: bool = False
    mode: Mode = Mode.GRIP
    tyre: Tyre = field(default_factory=Tyre)
    footprint: list[tuple[float, float]] | None = None
    side: Literal["left", "right"] = "left"

    def validate(self) -> None:
        if self.length <= 0:
            raise SettingsError("length must be positive")


def test_round_trip(tmp_path):
    car = Car(name="red", footprint=[(0.1, 0.2), (-0.1, 0.2)], mode=Mode.DRIFT)
    path = tmp_path / "cars" / "red.json"
    car.save(path)
    assert Car.load(path) == car
    assert json.loads(path.read_text())["schema"] == 3


def test_missing_values_use_defaults():
    car = Car.from_dict({"schema": 3, "name": "red"})
    assert car.length == 0.55
    assert car.tyre == Tyre()


def test_required_value_missing():
    with pytest.raises(SettingsError, match="missing required setting 'name'"):
        Car.from_dict({"schema": 3})


def test_unknown_key_rejected():
    with pytest.raises(SettingsError, match="unknown setting"):
        Car.from_dict({"schema": 3, "name": "red", "colour": "blue"})


@pytest.mark.parametrize(
    "bad",
    [
        {"length": "long"},
        {"beams": 3.5},
        {"beams": True},  # bool isn't an int here
        {"drift": 1},
        {"mode": "sideways"},
        {"side": "up"},
        {"footprint": [[1.0]]},
        {"tyre": {"schema": 1, "mu": "x"}},
    ],
)
def test_wrong_types_rejected(bad):
    with pytest.raises(SettingsError):
        Car.from_dict({"schema": 3, "name": "red", **bad})


def test_int_accepted_for_float():
    car = Car.from_dict({"schema": 3, "name": "red", "length": 1})
    assert car.length == 1.0
    assert isinstance(car.length, float)


def test_validate_runs_on_load_and_replace():
    with pytest.raises(SettingsError, match="positive"):
        Car.from_dict({"schema": 3, "name": "red", "length": -1})
    with pytest.raises(SettingsError):
        Car(name="red").replace(length=0)


def test_old_schema_is_upgraded():
    car = Car.from_dict({"schema": 1, "name": "red", "len": 0.4})
    assert car.length == 0.4
    assert car.mode is Mode.GRIP


def test_newer_schema_refused():
    with pytest.raises(SettingsError, match="update the app"):
        Car.from_dict({"schema": 4, "name": "red"})


def test_missing_schema_refused():
    with pytest.raises(SettingsError, match="schema"):
        Car.from_dict({"name": "red"})


def test_invalid_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    with pytest.raises(SettingsError, match="invalid JSON"):
        Car.load(path)


def test_settings_are_frozen():
    car = Car(name="red")
    with pytest.raises(AttributeError):
        car.length = 2.0  # type: ignore[misc]


def test_save_leaves_no_temp_files(tmp_path):
    Car(name="red").save(tmp_path / "red.json")
    assert [p.name for p in tmp_path.iterdir()] == ["red.json"]
