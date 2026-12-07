"""Lightweight live progress tracking for long-running compute tasks (tqdm + atomic JSON status)."""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, TypeVar

from tqdm import tqdm

T = TypeVar("T")


class ProgressTracker:
    """Track multi-stage compute jobs with plain tqdm bars and an atomic live JSON status file."""

    def __init__(
        self,
        task: str,
        n_stages: int,
        status_path: Path | None = None,
        show_progress: bool = True,
        write_interval_s: float = 0.5,
    ) -> None:
        self.task = task
        self.n_stages = max(1, int(n_stages))
        self.status_path = status_path
        self.show_progress = bool(show_progress)
        self.write_interval_s = float(write_interval_s)

        self._start_t = time.monotonic()
        self._stage_start_t = self._start_t
        self._last_write_t = 0.0
        self._stage_idx = 0
        self._stage_label = "Initializing"
        self._current = 0
        self._total: int | None = None
        self._item: str | None = None
        self._status = "running"
        self._error: str | None = None
        self._message: str | None = None

    def __enter__(self) -> "ProgressTracker":
        self._start_t = time.monotonic()
        self._stage_start_t = self._start_t
        self._write_status(force=True)
        return self

    def __exit__(self, exc_type: Any, exc_val: BaseException | None, exc_tb: Any) -> bool:
        if exc_val is not None:
            self._status = "failed"
            self._error = f"{type(exc_val).__name__}: {exc_val}"
            self._write_status(force=True)
            return False
        if self._status == "running":
            self.finish()
        return False

    def stage(self, stage_idx: int, label: str, total: int | None = None) -> None:
        """Advance to a new numbered stage and flush status immediately."""
        self._stage_idx = int(stage_idx)
        self._stage_label = label
        self._stage_start_t = time.monotonic()
        self._current = 0
        self._total = int(total) if total is not None else None
        self._item = None
        if self.show_progress:
            print(f"[{self._stage_idx}/{self.n_stages}] {label}", flush=True)
        self._write_status(force=True)

    def update(self, current: int, total: int | None = None, item: str | None = None, force: bool = False) -> None:
        """Update item-level progress within the active stage."""
        self._current = int(current)
        if total is not None:
            self._total = int(total)
        if item is not None:
            self._item = item
        self._write_status(force=force)

    def iter(
        self,
        iterable: Iterable[T],
        desc: str,
        total: int | None = None,
        item_label: Callable[[T], str] | None = None,
    ) -> Iterator[T]:
        """Wrap an iterable in plain tqdm while updating the live JSON status file."""
        if total is None and hasattr(iterable, "__len__"):
            total = len(iterable)  # type: ignore[arg-type]
        self._current = 0
        self._total = int(total) if total is not None else None
        self._item = None
        self._write_status(force=True)

        bar = tqdm(
            iterable,
            desc=desc,
            total=total,
            disable=not self.show_progress,
            dynamic_ncols=True,
            mininterval=max(0.1, self.write_interval_s),
        )
        try:
            for idx, val in enumerate(bar, start=1):
                lbl = item_label(val) if item_label is not None else None
                if lbl and self.show_progress:
                    bar.set_postfix_str(lbl, refresh=False)
                is_boundary = idx == 1 or (total is not None and idx >= total)
                self.update(idx, total=total, item=lbl, force=is_boundary)
                yield val
        finally:
            bar.close()

    def finish(self, message: str | None = None) -> None:
        """Mark the task done and flush final JSON state."""
        self._status = "done"
        self._message = message
        if self._total is not None:
            self._current = self._total
        self._write_status(force=True)

    def _write_status(self, force: bool = False) -> None:
        if self.status_path is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_write_t) < self.write_interval_s:
            return
        self._last_write_t = now

        elapsed_s = round(max(0.0, now - self._start_t), 2)
        stage_elapsed = max(0.0, now - self._stage_start_t)
        if self._status == "done":
            pct = 100.0
            eta_s: float | None = 0.0
        elif self._total is not None and self._total > 0:
            pct = round(min(100.0, 100.0 * self._current / self._total), 1)
            if self._current > 0 and self._current < self._total and stage_elapsed > 0:
                rate = self._current / stage_elapsed
                eta_s = round((self._total - self._current) / rate, 2)
            elif self._current >= self._total:
                eta_s = 0.0
            else:
                eta_s = None
        else:
            pct = round(100.0 * max(0, self._stage_idx - 1) / self.n_stages, 1)
            eta_s = None

        payload: dict[str, Any] = {
            "task": self.task,
            "status": self._status,
            "stage_idx": self._stage_idx,
            "n_stages": self.n_stages,
            "stage": self._stage_label,
            "current": self._current,
            "total": self._total,
            "pct": pct,
            "item": self._item,
            "elapsed_s": elapsed_s,
            "eta_s": eta_s,
            "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        if self._message is not None:
            payload["message"] = self._message
        if self._error is not None:
            payload["error"] = self._error

        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.status_path.with_name(self.status_path.name + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, self.status_path)
