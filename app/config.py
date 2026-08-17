from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # Application
    app_name: str = "AI Studio Suite Pro"
    app_version: str = "4.0.0"
    host: str = "127.0.0.1"
    port: int = 8000
    environment: Literal["development", "production"] = "development"

    # Paths
    data_dir: Path = BASE_DIR / "data"
    generated_dir: Path = BASE_DIR / "generated"
    uploads_dir: Path = BASE_DIR / "uploads"
    web_dir: Path = BASE_DIR / "app" / "web"
    database_path: Path = BASE_DIR / "data" / "studio.db"

    # Ollama
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_timeout_seconds: float = 600.0
    default_chat_model: str = "qwen3.5:4b"
    default_vision_model: str = "qwen3.5:4b"
    prompt_planner_model: str | None = None
    keep_alive: str = "10m"

    # Image generation
    default_image_profile: str = "sdxl"
    force_device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    enable_model_cpu_offload: bool = True
    hf_token: str | None = None
    max_image_size: int = Field(default=1664, ge=512, le=4096)
    max_image_pixels: int = Field(default=1_900_000, ge=262_144, le=8_388_608)
    max_history_items: int = Field(default=200, ge=10, le=5000)

    # Uploads
    max_upload_mb: int = Field(default=12, ge=1, le=100)
    max_vision_dimension: int = Field(default=2048, ge=512, le=4096)

    # Research / web grounding
    research_enabled: bool = True
    research_timeout_seconds: float = 12.0
    research_max_results: int = Field(default=8, ge=1, le=20)
    research_fetch_pages: bool = True
    research_max_page_chars: int = Field(default=6000, ge=500, le=20000)
    github_token: str | None = None
    stackexchange_key: str | None = None

    # Optional Google Programmable Search. Google closed this API to new
    # customers in 2026; this remains available for existing accounts.
    google_search_api_key: str | None = None
    google_search_cx: str | None = None

    # CORS
    allow_origins: str = "*"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("ollama_base_url")
    @classmethod
    def normalize_ollama_url(cls, value: str) -> str:
        return value.rstrip("/")

    @property
    def origins(self) -> list[str]:
        value = self.allow_origins.strip()
        if not value or value == "*":
            return ["*"]
        return [item.strip() for item in value.split(",") if item.strip()]

    @property
    def google_search_available(self) -> bool:
        return bool(self.google_search_api_key and self.google_search_cx)

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.generated_dir,
            self.uploads_dir,
            self.web_dir,
            self.database_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
