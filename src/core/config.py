"""Service configuration: YAML file + environment overrides.

Precedence (highest first): init kwargs > env vars (MATHSOLVER_*, nested with "__") > YAML.
The YAML path defaults to configs/inference.yaml and can be changed with MATHSOLVER_CONFIG.
"""
from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

try:
    APP_VERSION = _pkg_version("mathsolver")  # the distribution name in pyproject.toml
except PackageNotFoundError:  # running from a source tree without `uv sync`
    APP_VERSION = "0.0.0+local"

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/core/config.py -> repo root
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "inference.yaml"


class SamplingConfig(BaseModel):
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 2048


class VLMConfig(BaseModel):
    base_url: str = "http://localhost:8001/v1"
    model: str = "Qwen2.5-VL-3B-Instruct"
    adapter: str | None = None  # vLLM LoRA module name; when set it is sent as the model id
    api_key: str = "EMPTY"
    timeout_s: float = 120.0
    max_retries: int = 2
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)

    @property
    def request_model(self) -> str:
        return self.adapter or self.model


class OCRConfig(BaseModel):
    engine: str | None = None  # None -> no OCR
    device: str = "cpu"


class PreprocessConfig(BaseModel):
    max_side: int = 1024
    min_side: int = 56  # Qwen2.5-VL needs at least 2 x 28px patches per side


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    max_upload_mb: int = 10
    max_concurrency: int = 4
    queue_timeout_s: float = 30.0  # wait this long for a free slot, then 503 server_busy
    log_level: str = "INFO"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MATHSOLVER_", env_nested_delimiter="__", extra="ignore")

    vlm: VLMConfig = Field(default_factory=VLMConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    api: APIConfig = Field(default_factory=APIConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_path = Path(os.environ.get("MATHSOLVER_CONFIG", DEFAULT_CONFIG))
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
        if yaml_path.exists():
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path))
        return tuple(sources)


@lru_cache
def get_settings() -> Settings:
    return Settings()
