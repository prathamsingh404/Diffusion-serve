"""One resident adapter, one worker. No mid-step joins."""

import random
from collections import deque
from time import perf_counter

from .engine import generate
from .memory import Guard, estimate, snapshot
from .state import Options, Request


class Scheduler:
    def __init__(self, adapter, mode="memory", capacity=64, size=4, guard=None):
        if (
            mode
            not in (
                "sequential",
                "fifo",
                "fixed",
                "bucket",
                "memory",
                "aging",
                "deadline",
            )
            or min(size, capacity) < 1
        ):
            raise ValueError("invalid scheduler")
        self.adapter = adapter
        self.mode = mode
        self.size = size
        self.guard = guard or Guard()
        self.capacity = capacity
        self.queue = deque()

    def add(self, r):
        if len(self.queue) >= self.capacity:
            r.move("REJECTED")
            r.reason = "queue full"
            return
        if not r.check():
            return
        r.prepare(self.adapter)
        r.metrics["prepared"] = True
        length = len(r.ids) + len(r.tail) + r.options.length
        r.metrics.update(
            cost=length * r.options.steps,
            estimated_bytes=sum(estimate(1, length).values()),
        )
        self.queue.append(r)

    def take(self):
        self.queue = deque(r for r in self.queue if r.check())
        if not self.queue:
            return []
        first = self.queue[0]
        if self.mode == "deadline":
            first = min(self.queue, key=lambda r: r.deadline)
        if self.mode == "aging":
            first = min(
                self.queue, key=lambda r: r.arrival - min(10, max(0, r.priority)) * 0.1
            )
        self.queue.remove(first)
        batch = [first]
        if self.mode in ("sequential", "fifo"):
            return batch
        compatible = [
            r
            for r in self.queue
            if r.options == first.options
            and (r.suffix is None) == (first.suffix is None)
        ]
        if self.mode in ("bucket", "memory"):
            compatible.sort(key=lambda r: abs(len(r.ids) - len(first.ids)))
        if self.mode == "memory":
            stats = snapshot(self.adapter.spec.device == "cuda")
        for r in compatible:
            if len(batch) >= self.size:
                break
            if self.mode == "memory":
                trial = batch + [r]
                width = (
                    max(len(q.ids) for q in trial)
                    + max(len(q.tail) for q in trial)
                    + r.options.length
                )
                if (
                    self.guard.decision(
                        stats, sum(estimate(len(trial), width).values())
                    )
                    != "admit"
                ):
                    continue
            batch.append(r)
            self.queue.remove(r)
        return batch

    def run(self, batch):
        if not batch:
            return
        for r in batch:
            r.metrics["wait_ms"] = (perf_counter() - r.arrival) * 1000
        generate(self.adapter, batch, self.guard)
        for r in batch:
            if r.status == "QUEUED":
                r.reason = "busy"
                r.move("REJECTED")


def arrivals(count, rate, bursty, seed=42):
    rng = random.Random(seed)
    for i in range(count):
        at = (i // 4 * 4 if bursty else i) / rate
        yield (
            at,
            Request(
                "Answer with a number. "
                + ("Think carefully. " * rng.choice([0, 1, 8]))
                + "What is 3 + 4?",
                Options(length=rng.choice([8, 16]), steps=4),
                priority=rng.randrange(4),
                task="qa",
            ),
        )
