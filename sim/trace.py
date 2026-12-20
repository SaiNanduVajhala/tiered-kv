"""Streaming readers and basic analysis for Mooncake JSONL traces."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class Request:
    timestamp: float
    blocks: tuple[int, ...]
    input_length: int | None = None
    output_length: int | None = None


def load_requests(path: str | Path) -> Iterator[Request]:
    """Yield requests one at a time without loading the JSONL file into memory."""
    with Path(path).open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                yield Request(
                    timestamp=record["timestamp"],
                    blocks=tuple(record["hash_ids"]),
                    input_length=record.get("input_length"),
                    output_length=record.get("output_length"),
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid trace record on line {line_number}") from exc
