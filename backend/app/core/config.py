from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BASE_DIR.parent


@dataclass(frozen=True)
class Settings:
    app_name: str = "DataPilot AI"
    api_prefix: str = "/api/v1"
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DATAPILOT_DATA_DIR", str(BASE_DIR / "data"))).resolve()
    )
    sample_data_dir: Path = field(default_factory=lambda: (REPO_ROOT / "sample_data").resolve())
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("DATAPILOT_MAX_UPLOAD_MB", "25")))
    max_rows: int = field(default_factory=lambda: int(os.getenv("DATAPILOT_MAX_ROWS", "50000")))
    max_cols: int = field(default_factory=lambda: int(os.getenv("DATAPILOT_MAX_COLS", "200")))
    default_budget_seconds: int = field(
        default_factory=lambda: int(os.getenv("DATAPILOT_DEFAULT_BUDGET_SECONDS", "120"))
    )
    storage_mode: str = field(
        default_factory=lambda: (
            "ephemeral" if os.getenv("DATAPILOT_STORAGE_MODE", "local").strip().lower() == "ephemeral" else "local"
        )
    )
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in os.getenv(
                "DATAPILOT_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(",")
            if origin.strip()
        )
    )
    cors_origin_regex: str = field(
        default_factory=lambda: os.getenv("DATAPILOT_CORS_ORIGIN_REGEX", "").strip()
    )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
