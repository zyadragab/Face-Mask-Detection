"""Backend configuration.

Every value can be overridden with an environment variable of the same name
(case-insensitive) or in the `.env` file next to this folder. See `.env.example`.
Relative paths are resolved against the `backend` folder, not the current directory.
The trained checkpoint lives in the project-level `model_weights` folder (next to `backend`).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    # ---- Model files -------------------------------------------------------------
    checkpoint_path: Path = Path("../model_weights/best_model.pth")   # project-level model_weights/
    yunet_model_path: Path = Path("models/face_detection_yunet_2023mar.onnx")
    auto_download_yunet: bool = True          # download the official YuNet file if missing
    device: Literal["auto", "cpu", "cuda"] = "auto"
    warmup_on_start: bool = True              # run one dummy detection + classification at startup

    # ---- Face detection (YuNet) ----------------------------------------------------
    detection_score_threshold: float = Field(0.6, ge=0.0, le=1.0)
    detection_nms_threshold: float = Field(0.3, ge=0.0, le=1.0)
    detection_top_k: int = Field(5000, ge=1)
    detection_max_side: int = Field(1280, ge=0)   # detect on a copy no larger than this; 0 = off

    # ---- Face cropping (experiment with these) -------------------------------------
    # Fraction of the detected box's width/height added on EACH side before cropping.
    crop_margin: float = Field(0.15, ge=0.0, le=1.0)
    crop_resize_interpolation: Literal["nearest", "bilinear", "bicubic", "lanczos", "box"] = "bicubic"
    # false = the (taller-than-wide) face box is stretched to 128x128, true = the crop window is
    # made square first so the face is not distorted. Experimental: compare with scripts/evaluate_crops.py.
    crop_square: bool = False

    # ---- Live camera and video streaming -------------------------------------------
    stream_max_side: int = Field(960, ge=0)       # frames larger than this are downscaled; 0 = off
    stream_jpeg_quality: int = Field(75, ge=30, le=100)
    video_max_output_fps: float = Field(15.0, gt=0)  # frames/second sent to the client at most

    # ---- Image upload ---------------------------------------------------------------
    image_jpeg_quality: int = Field(90, ge=30, le=100)
    max_image_mb: int = Field(20, ge=1)

    # ---- Video upload ---------------------------------------------------------------
    max_video_mb: int = Field(500, ge=1)
    video_temp_dir: Path = Path("temp/videos")
    video_ttl_minutes: int = Field(60, ge=1)      # uploaded videos older than this are deleted

    # ---- CORS ----------------------------------------------------------------------
    # Any http://localhost:<port> and http://127.0.0.1:<port> is always allowed.
    # Add other origins here, comma-separated.
    cors_extra_origins: str = ""

    @field_validator("checkpoint_path", "yunet_model_path", "video_temp_dir", mode="after")
    @classmethod
    def _resolve_relative(cls, value: Path) -> Path:
        return value if value.is_absolute() else (BACKEND_DIR / value).resolve()

    @property
    def extra_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_extra_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
