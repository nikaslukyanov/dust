"""Completion-time accounting, separate from the legacy training-step CUDA cap.

The launcher must start this clock before setup and supply all prior occupied time,
including failed/killed processes. Idle time between processes is excluded. For
GPU occupancy it must synchronize CUDA before measurement boundaries. The trainer
must finish validation and durable weight publication before recording completion.
This module neither performs those actions nor recovers externally killed work.
"""
from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import Callable, Iterable

from checkpoint import file_hash
from run_metrics import nonnegative


@dataclass(frozen=True)
class CompletedCheckpoint:
    step: int
    validation_loss: float
    completed_seconds: float
    weights_sha256: str
    configuration_sha256: str
    scope: str


def _digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def select_checkpoint(records: Iterable[CompletedCheckpoint], *, cap_seconds: float,
                      configuration_sha256: str, scope: str) -> CompletedCheckpoint | None:
    """Validate every completed record and return the first minimum within the cap.

    Steps must increase and completion times must not decrease. Configuration
    identity must cover the frozen model/data/evaluation and resume settings.
    Incomplete data is invalid; late completed records are valid but ineligible.
    """
    if not nonnegative(cap_seconds) or cap_seconds == 0:
        raise ValueError('cap_seconds must be positive and finite')
    if not _digest(configuration_sha256) or scope not in ('cpu-wall', 'gpu-occupancy'):
        raise ValueError('invalid configuration digest or occupancy scope')
    best = None
    previous_step, previous_seconds = -1, 0.0
    for record in records:
        if (not isinstance(record, CompletedCheckpoint)
                or type(record.step) is not int or record.step <= previous_step
                or not nonnegative(record.completed_seconds) or record.completed_seconds < previous_seconds
                or type(record.validation_loss) not in (int, float)
                or not nonnegative(abs(record.validation_loss))
                or not _digest(record.weights_sha256)
                or record.configuration_sha256 != configuration_sha256 or record.scope != scope):
            raise ValueError('invalid, nonmonotonic or incompatible completed checkpoint')
        previous_step, previous_seconds = record.step, record.completed_seconds
        if record.completed_seconds <= cap_seconds and (best is None or record.validation_loss < best.validation_loss):
            best = record
    return best


class OccupancyClock:
    """One process's elapsed wall time plus externally accounted prior occupancy.

    ``process_start`` may be captured by the launcher before construction. On
    resume, ``completed`` holds previous immutable records and their completion
    times must fit inside ``prior_occupancy_seconds``. Explicit ``scope`` labels
    CPU toy evidence or GPU occupancy; it does not detect or synchronize devices.
    """

    def __init__(self, *, cap_seconds: float, configuration_sha256: str, scope: str,
                 prior_occupancy_seconds: float = 0, process_start: float | None = None,
                 completed: Iterable[CompletedCheckpoint] = (),
                 monotonic: Callable[[], float] = time.monotonic):
        self.cap_seconds = cap_seconds
        self.configuration_sha256 = configuration_sha256
        self.scope = scope
        self._completed = tuple(completed)
        self.best_checkpoint()
        if (not nonnegative(prior_occupancy_seconds)
                or any(record.completed_seconds > prior_occupancy_seconds for record in self._completed)):
            raise ValueError('prior occupancy must include all previous completions')
        self._prior = prior_occupancy_seconds
        self._monotonic = monotonic
        self._start = monotonic() if process_start is None else process_start
        if not nonnegative(self._start):
            raise ValueError('invalid process start')
        self._last = self._start
        self.elapsed_seconds()

    @property
    def completed(self) -> tuple[CompletedCheckpoint, ...]:
        return self._completed

    def elapsed_seconds(self) -> float:
        now = self._monotonic()
        if not nonnegative(now) or now < self._last:
            raise ValueError('invalid or nonmonotonic clock')
        elapsed = self._prior + (now - self._start)
        if not nonnegative(elapsed):
            raise ValueError('occupancy overflow')
        self._last = now
        return elapsed

    def complete_checkpoint(self, *, step: int, validation_loss: float,
                            weights_path: str | Path) -> CompletedCheckpoint:
        """Hash already published weights, then sample and record completion.

        The caller must not mutate the published file after completion. Missing
        files or invalid records fail without appending a completed checkpoint.
        """
        digest = file_hash(weights_path)
        record = CompletedCheckpoint(step, validation_loss, self.elapsed_seconds(), digest,
                                     self.configuration_sha256, self.scope)
        completed = self._completed + (record,)
        select_checkpoint(completed, cap_seconds=self.cap_seconds,
                          configuration_sha256=self.configuration_sha256, scope=self.scope)
        self._completed = completed
        return record

    def best_checkpoint(self) -> CompletedCheckpoint | None:
        return select_checkpoint(self._completed, cap_seconds=self.cap_seconds,
                                 configuration_sha256=self.configuration_sha256, scope=self.scope)
