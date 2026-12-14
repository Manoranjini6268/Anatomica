"""Runtime settings and resource budgets (A7)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field


def default_home() -> Path:
    return Path(os.environ.get("ANATOMICA_HOME", Path.home() / ".anatomica"))


class Settings(BaseModel):
    home: Path = Field(default_factory=default_home)
    device: str = "cpu"
    dtype: str = "float32"
    # Resource budgets
    max_seq_len: int = Field(128, ge=2, le=2048)
    max_cache_mb: int = Field(512, ge=0, description="Activation cache budget inside the worker")
    max_queued_jobs: int = Field(8, ge=1, le=256)
    max_parallel_jobs: int = Field(1, ge=1, le=1, description="v1 runs one isolated inference worker")
    max_sweep_cells: int = Field(4096, ge=1)
    patch_batch_size: int = Field(16, ge=1, le=512)
    memory_budget_mb: int = Field(6144, ge=256, description="Refuse jobs whose estimate exceeds this")
    allow_remote_code: bool = False
    host: str = "127.0.0.1"
    port: int = 8765

    @property
    def db_path(self) -> Path:
        return self.home / "anatomica.sqlite3"

    @property
    def artifact_dir(self) -> Path:
        return self.home / "artifacts"

    @property
    def settings_path(self) -> Path:
        return self.home / "settings.json"

    def ensure_dirs(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, home: Path | None = None) -> "Settings":
        home = home or default_home()
        path = home / "settings.json"
        data: dict = {}
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        data["home"] = home
        return cls(**data)

    def save(self) -> None:
        self.ensure_dirs()
        payload = self.model_dump(mode="json", exclude={"home"})
        tmp = self.settings_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.settings_path)
