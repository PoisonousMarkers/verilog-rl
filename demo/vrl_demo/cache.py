"""Stores finished results for gallery examples (greedy decoding only), keyed by backend, weights and
settings, so a CPU-only deployment answers the gallery instantly. Fill it ahead of time with
`python precompute.py`; live greedy runs on gallery examples are added as they happen."""
from __future__ import annotations

import json
import threading
from pathlib import Path

from .pipeline import Evaluation


class ResultCache:
    def __init__(self, path: Path, backend: str):
        self.path, self.backend = Path(path), backend
        self._lock = threading.Lock()
        try:
            self.data = json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            self.data = {}

    def key(self, slot, example, params) -> str | None:
        if example is None or params.temperature > 0 or self.backend == "mock":
            return None
        return f"{self.backend}|{slot.model}|{slot.adapter or ''}|{example.id}|{params.max_new_tokens}"

    def get(self, slot, example, params):
        k = self.key(slot, example, params)
        hit = self.data.get(k) if k else None
        if not hit:
            return None
        return {"response": hit["response"], "seconds": hit["seconds"],
                "evaluation": Evaluation.from_dict(hit["evaluation"])}

    def put(self, slot, example, params, response: str, ev: Evaluation, seconds: float):
        k = self.key(slot, example, params)
        if not k:
            return
        with self._lock:
            self.data[k] = {"response": response, "seconds": round(seconds, 2), "evaluation": ev.to_dict()}
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.data, indent=1))
                tmp.replace(self.path)
            except OSError:
                pass  # read-only deployments still work, just without new cache entries
