"""Timing helper + append-only JSONL log used by the live server and the benchmarks."""
import json
import time
from contextlib import contextmanager

from config import RESULTS


class Stopwatch:
    def __init__(self):
        self.ms = {}

    @contextmanager
    def stage(self, name):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = round((time.perf_counter() - t) * 1000, 1)


def log_jsonl(row: dict, name: str = "live_log.jsonl"):
    with open(RESULTS / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
