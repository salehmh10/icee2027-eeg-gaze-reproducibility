"""Pure stopping policy and persistent hourly cooling; no EEG/model access."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('w', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass
class EarlyStopping:
    max_epochs: int = 100
    min_epochs: int = 30
    patience: int = 10
    min_delta: float = 0.0
    epoch: int = 0
    best_epoch: int = 0
    best_loss: float | None = None
    bad_epochs: int = 0

    def __post_init__(self):
        if not (0 < self.min_epochs < self.max_epochs and self.patience > 0
                and math.isfinite(self.min_delta) and self.min_delta >= 0):
            raise ValueError('Invalid stopping policy')

    def observe(self, epoch, loss):
        loss = float(loss)
        if epoch != self.epoch + 1 or epoch > self.max_epochs or not math.isfinite(loss):
            raise ValueError('Expected next epoch and finite validation loss')
        improved = self.best_loss is None or loss < self.best_loss - self.min_delta
        if improved:
            self.best_loss, self.best_epoch = loss, epoch
        self.bad_epochs = 0 if epoch <= self.min_epochs or improved else self.bad_epochs + 1
        self.epoch = epoch
        reason = ('max_epochs' if epoch == self.max_epochs else
                  'patience' if epoch > self.min_epochs and self.bad_epochs >= self.patience else None)
        return dict(improved=improved, should_stop=reason is not None, reason=reason,
                    bad_epochs=self.bad_epochs, best_epoch=self.best_epoch, best_loss=self.best_loss)

    def state_dict(self):
        return asdict(self)

    @classmethod
    def from_state_dict(cls, state):
        return cls(**state)


class CoolingBudget:
    """One work clock across all models/phases. Offline time is never work.

    Rest is persisted as a wall-clock deadline, so an interrupted rest resumes
    only its remaining duration. Active work is checked at safe batch/denoiser
    boundaries; the bound can be exceeded by at most the current operation.
    """
    def __init__(self, path, work_seconds=3600, rest_seconds=600, *,
                 monotonic=time.monotonic, wall=time.time, sleep=time.sleep,
                 emit=print, cancelled=lambda: False):
        self.path = Path(path)
        self.work_seconds, self.rest_seconds = float(work_seconds), float(rest_seconds)
        if min(self.work_seconds, self.rest_seconds) <= 0:
            raise ValueError('Cooling durations must be positive')
        self.monotonic, self.wall, self.sleep = monotonic, wall, sleep
        self.emit, self.cancelled = emit, cancelled
        self.state = dict(active_seconds=0.0, total_work_seconds=0.0,
                          completed_rests=0, rest_until_utc=None,
                          work_seconds=self.work_seconds, rest_seconds=self.rest_seconds)
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding='utf-8'))
            if (self.state['work_seconds'], self.state['rest_seconds']) != (
                    self.work_seconds, self.rest_seconds):
                raise ValueError('Existing cooling policy differs')
        self.last = self.last_flush = self.monotonic()

    def _account(self):
        now = self.monotonic()
        if self.state['rest_until_utc'] is None:
            elapsed = max(0.0, now - self.last)
            self.state['active_seconds'] += elapsed
            self.state['total_work_seconds'] += elapsed
        self.last = now

    def flush(self):
        self._account()
        atomic_json(self.path, self.state)
        self.last_flush = self.monotonic()

    def snapshot(self):
        self._account()
        return dict(self.state)

    def check(self, before_rest=None):
        self._account()
        if self.cancelled():
            self.flush()
            raise KeyboardInterrupt
        if self.state['rest_until_utc'] is None and self.state['active_seconds'] >= self.work_seconds:
            if before_rest is not None:
                before_rest()
            self._account()
            self.state['rest_until_utc'] = self.wall() + self.rest_seconds
            self.flush()
        if self.state['rest_until_utc'] is not None:
            announced = -1
            while (remaining := self.state['rest_until_utc'] - self.wall()) > 0:
                if self.cancelled():
                    self.flush()
                    raise KeyboardInterrupt
                minute = math.ceil(remaining / 60)
                if minute != announced:
                    self.emit(f'Cooling: {math.ceil(remaining)} seconds remaining.', flush=True)
                    announced = minute
                self.sleep(min(1.0, remaining))
            self.state['rest_until_utc'] = None
            self.state['active_seconds'] = 0.0
            self.state['completed_rests'] += 1
            self.last = self.monotonic()
            self.flush()
            self.emit('Cooling completed; resuming.', flush=True)
        elif self.monotonic() - self.last_flush >= 60:
            self.flush()

    def finish(self):
        """Commit work accounting without adding an unnecessary final rest."""
        self.flush()
