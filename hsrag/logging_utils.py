from __future__ import annotations

import json
import time
from dataclasses import asdict, is_dataclass
from typing import Any

from rich.console import Console

console = Console()


def _jsonable(x: Any) -> Any:
    if is_dataclass(x):
        return asdict(x)
    if hasattr(x, "model_dump"):
        return x.model_dump()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return str(x)


def log_event(event: str, **fields: Any) -> None:
    payload = {"ts": time.time(), "event": event, **{k: _jsonable(v) for k, v in fields.items()}}
    console.print(json.dumps(payload, ensure_ascii=False))

