"""Local training in a separate process, so the window never blocks (design 12.6).

The trainer runs in a spawned process and reports through a queue: logs, evaluations, the
track it's on and sampled car positions. The window drains the queue every frame and only
draws. Speed, pause and stop go the other way through shared values.

The child is spawned, so it re-imports the parent's main script: a script that starts training
has to keep its window imports under `if __name__ == "__main__"` (`sdc view` does).
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import queue
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sdc.training.trainer import TrainSettings

Message = tuple[str, dict[str, Any]]


def _work(
    folder: str,
    settings: dict[str, Any] | None,
    overrides: dict[str, Any],
    messages: Any,
    speed: Any,
    paused: Any,
    stopping: Any,
) -> None:
    def report(kind: str, data: dict[str, Any]) -> None:
        # frames are only a view and can be dropped; everything else must arrive
        with contextlib.suppress(queue.Full):
            messages.put((kind, data), block=kind != "frame", timeout=5)

    def pace() -> float:
        while paused.is_set() and not stopping.is_set():
            time.sleep(0.05)
        return float(speed.value)

    try:
        from sdc.training.trainer import Trainer, TrainSettings

        base = TrainSettings.from_dict(settings) if settings else TrainSettings()
        trainer = Trainer(Path(folder), base.replace(**overrides) if overrides else base)
        trainer.run(stop=stopping.is_set, report=report, pace=pace)
    except Exception as e:
        report("error", {"message": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()})


class LocalTraining:
    def __init__(
        self,
        folder: Path,
        settings: TrainSettings | None = None,
        speed: float = 1.0,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        """`overrides` change fields of the settings in the child, so the window never has to
        import the trainer (and TensorFlow) just to build them."""
        self.folder = folder
        ctx = mp.get_context("spawn")  # a clean interpreter: no window, no GL in the child
        self.messages: Any = ctx.Queue(maxsize=512)
        self.speed: Any = ctx.Value("d", speed)
        self.paused: Any = ctx.Event()
        self.stopping: Any = ctx.Event()
        args = (
            str(folder),
            settings.to_dict() if settings else None,
            overrides or {},
            self.messages,
            self.speed,
            self.paused,
            self.stopping,
        )
        self.stop_asked = 0.0  # monotonic time Stop was pressed
        self.process = ctx.Process(target=_work, args=args, daemon=True)
        self.process.start()

    @property
    def alive(self) -> bool:
        return self.process.is_alive()

    def poll(self, limit: int = 500) -> list[Message]:
        """Messages waiting in the queue, oldest first, without blocking."""
        out: list[Message] = []
        for _ in range(limit):
            try:
                out.append(self.messages.get_nowait())
            except queue.Empty:
                break
        return out

    def set_speed(self, speed: float) -> None:
        self.speed.value = speed

    def pause(self, on: bool) -> None:
        if on:
            self.paused.set()
        else:
            self.paused.clear()

    def kill(self) -> None:
        """Stop it now, without saving. Checkpoints are swapped in whole, so the last one
        on disk stays good and the run resumes from there."""
        self.stopping.set()
        if self.alive:
            self.process.terminate()
            self.process.join(5)

    def stop(self, wait: float = 0.0) -> None:
        """Ask the run to stop; it checkpoints first, so give it `wait` seconds to finish."""
        self.stop_asked = self.stop_asked or time.monotonic()
        self.stopping.set()
        self.paused.clear()
        deadline = time.monotonic() + wait
        while self.alive and time.monotonic() < deadline:
            self.poll()  # a full queue would leave the child blocked on put
            self.process.join(0.1)
