from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    values: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> "Config":
        with Path(path).open(encoding="utf-8") as stream:
            values = yaml.safe_load(stream)
        return cls(values)

    def section(self, name: str) -> dict[str, Any]:
        return self.values[name]
