"""Versioned settings saved as JSON.

Each settings type is a frozen dataclass subclassing `Settings`. Files carry a "schema"
number; old files are upgraded through `MIGRATIONS`, newer ones are refused.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import os
import tempfile
import types
import typing
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar, TypeVar, Union

SCHEMA_KEY = "schema"

# old schema number -> function that upgrades a dict from that version to the next
Migrations = dict[int, Callable[[dict[str, Any]], dict[str, Any]]]

S = TypeVar("S", bound="Settings")


class SettingsError(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class Settings:
    SCHEMA: ClassVar[int] = 1
    MIGRATIONS: ClassVar[Migrations] = {}

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Override to check values. Raise SettingsError if something is wrong."""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {SCHEMA_KEY: self.SCHEMA}
        for field in dataclasses.fields(self):
            data[field.name] = _encode(getattr(self, field.name))
        return data

    @classmethod
    def from_dict(cls: type[S], data: Mapping[str, Any]) -> S:
        if not isinstance(data, Mapping):
            raise SettingsError(f"{cls.__name__}: expected an object, got {type(data).__name__}")
        values = _upgrade(cls, dict(data))
        hints = typing.get_type_hints(cls)
        fields = {f.name: f for f in dataclasses.fields(cls) if f.init}

        unknown = sorted(set(values) - set(fields))
        if unknown:
            raise SettingsError(f"{cls.__name__}: unknown setting(s) {', '.join(unknown)}")

        kwargs = {}
        for name, field in fields.items():
            if name in values:
                kwargs[name] = _decode(values[name], hints[name], f"{cls.__name__}.{name}")
            elif (
                field.default is dataclasses.MISSING
                and field.default_factory is dataclasses.MISSING
            ):
                raise SettingsError(f"{cls.__name__}: missing required setting '{name}'")
        return cls(**kwargs)

    def save(self, path: str | os.PathLike[str]) -> None:
        # write to a temp file and swap it in, so a crash can't leave a half-written file
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls: type[S], path: str | os.PathLike[str]) -> S:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise SettingsError(f"{path}: invalid JSON ({e})") from e
        return cls.from_dict(data)

    def replace(self: S, **changes: Any) -> S:
        return dataclasses.replace(self, **changes)


def _upgrade(cls: type[Settings], values: dict[str, Any]) -> dict[str, Any]:
    version = values.pop(SCHEMA_KEY, None)
    if version is None:
        raise SettingsError(f"{cls.__name__}: missing '{SCHEMA_KEY}'")
    if isinstance(version, bool) or not isinstance(version, int):
        raise SettingsError(f"{cls.__name__}: '{SCHEMA_KEY}' must be an integer")
    if version > cls.SCHEMA:
        raise SettingsError(
            f"{cls.__name__}: file is schema {version} but this version supports up to "
            f"{cls.SCHEMA}, update the app"
        )
    while version < cls.SCHEMA:
        if version not in cls.MIGRATIONS:
            raise SettingsError(f"{cls.__name__}: can't upgrade schema {version}")
        values = cls.MIGRATIONS[version](values)
        version += 1
    return values


def _encode(value: Any) -> Any:
    if isinstance(value, Settings):
        return value.to_dict()
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (tuple, list)):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    return value


def _decode(value: Any, hint: Any, where: str) -> Any:
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)

    if hint is Any:
        return value

    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        for option in args:
            if option is type(None):
                continue
            try:
                return _decode(value, option, where)
            except SettingsError:
                pass
        raise SettingsError(f"{where}: {value!r} doesn't match any allowed type")

    if origin is typing.Literal:
        if value not in args:
            raise SettingsError(f"{where}: {value!r} is not one of {list(args)}")
        return value

    if origin in (list, tuple):
        if not isinstance(value, (list, tuple)):
            raise SettingsError(f"{where}: expected a list, got {type(value).__name__}")
        if origin is list or (len(args) == 2 and args[1] is Ellipsis):
            items = [_decode(v, args[0], f"{where}[{i}]") for i, v in enumerate(value)]
            return items if origin is list else tuple(items)
        if len(value) != len(args):
            raise SettingsError(f"{where}: expected {len(args)} items, got {len(value)}")
        return tuple(
            _decode(v, a, f"{where}[{i}]") for i, (v, a) in enumerate(zip(value, args, strict=True))
        )

    if origin is dict:
        if not isinstance(value, dict):
            raise SettingsError(f"{where}: expected an object, got {type(value).__name__}")
        return {str(k): _decode(v, args[1], f"{where}.{k}") for k, v in value.items()}

    if isinstance(hint, type) and issubclass(hint, Settings):
        return hint.from_dict(value)

    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        try:
            return hint(value)
        except ValueError:
            allowed = [m.value for m in hint]
            raise SettingsError(f"{where}: {value!r} is not one of {allowed}") from None

    # bool is a subclass of int in Python, so check it explicitly
    if hint is bool and isinstance(value, bool):
        return value
    if hint is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if hint is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if hint is str and isinstance(value, str):
        return value
    if hint in (bool, int, float, str):
        raise SettingsError(f"{where}: expected {hint.__name__}, got {value!r}")

    raise SettingsError(f"{where}: unsupported type {hint!r}")
