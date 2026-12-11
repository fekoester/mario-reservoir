"""
Parallel look-ahead for the teacher.

A :class:`RolloutPool` starts N processes, each with its own emulator (stable-retro allows one per
process). The teacher sends the saved emulator state of a decision together with one of its first
actions, a rollout process restores that state, plays the action and its continuations, and sends
back the score. The six first actions of a decision are scored at the same time, and all episode
workers of a training round share the same pool, so every CPU core helps whichever levels are still
running. The scores are exactly those of the sequential teacher (the emulator is deterministic).

    pool = RolloutPool(processes=8)          # before any worker processes are forked
    planner = SMWPlanner(rollouts=pool.client(0))
    ...
    pool.close()

Messages are pickled save-states (~430 KB). The rollout processes are started fresh ('spawn'), so
they never inherit an emulator from the caller (stable-retro refuses a second one per process).
Episode workers forked after the pool was created inherit its queues.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import queue

from mario_reservoir.smw.teacher import SMWPlanner, SMWPlannerConfig

_TIMEOUT_S = 900.0


def _serve(tasks, results, cfg: SMWPlannerConfig) -> None:
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    from mario_reservoir.smw.env import SMWEnv  # noqa: PLC0415  (import in the child, after fork)

    envs: dict[tuple, SMWEnv] = {}
    planner = SMWPlanner(cfg)
    while True:
        msg = tasks.get()
        if msg is None:
            break
        client, tag, root, a, start_x, start_y, grid = msg
        try:
            if grid not in envs:  # the pit check reads the tile grid, so the window must match the caller's
                for e in envs.values():
                    e.close()
                envs = {grid: SMWEnv('YoshiIsland2', rows=grid[0], cols=grid[1], rows_above=grid[2],
                                     cols_behind=grid[3])}
            results[client].put((tag, a, planner.score_first(envs[grid], root, a, start_x, start_y)))
        except Exception as exc:  # noqa: BLE001  (sent back to the caller, which raises it)
            results[client].put((tag, a, exc))


class RolloutPool:
    def __init__(self, processes: int | None = None, clients: int = 64, cfg: SMWPlannerConfig | None = None):
        ctx = mp.get_context('spawn')
        self.processes = int(processes or os.cpu_count() or 1)
        self._tasks = ctx.Queue()
        self._results = [ctx.Queue() for _ in range(clients)]
        self._procs = [ctx.Process(target=_serve, args=(self._tasks, self._results, cfg or SMWPlannerConfig()),
                                   daemon=True) for _ in range(self.processes)]
        for p in self._procs:
            p.start()

    def client(self, index: int) -> _Client:
        """Handle for one episode worker; concurrently running workers need different indices."""
        return _Client(self, index)

    def close(self) -> None:
        for _ in self._procs:
            self._tasks.put(None)
        for p in self._procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()

    def __enter__(self) -> RolloutPool:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _Client:
    def __init__(self, pool: RolloutPool, index: int):
        self.pool, self.index = pool, index
        self._tags = itertools.count()

    def score(self, root: tuple, actions: list[int], start_x: int, start_y: int, grid: tuple) -> list[float]:
        tag = (os.getpid(), next(self._tags))
        for a in actions:
            self.pool._tasks.put((self.index, tag, root, a, start_x, start_y, grid))
        got: dict[int, float] = {}
        while len(got) < len(actions):
            try:
                t, a, s = self.pool._results[self.index].get(timeout=_TIMEOUT_S)
            except queue.Empty as exc:
                raise RuntimeError('rollout processes did not answer') from exc
            if t != tag:  # a stale answer from an earlier episode on this client index
                continue
            if isinstance(s, Exception):
                raise s
            got[a] = s
        return [got[a] for a in actions]
