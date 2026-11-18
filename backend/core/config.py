"""
core/config.py – centralised settings via pydantic-settings
"""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # API
    GEMINI_API_KEY: str = ""

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True

    # Processing & Hyperparameters
    FRAME_SKIP: int = 3                  # GPU can handle every 3rd frame easily
    CONFIDENCE_THRESHOLD: float = 0.5
    ANOMALY_THRESHOLD: float = 0.65
    MAX_VIDEO_DURATION: int = 3600

    # Mathematical Formulation Hyperparameters
    EPSILON_MOTION_THRESHOLD: float = 0.5   # px motion cutoff for valid set V_t
    BASELINE_CALIB_FRAMES: int = 20         # initial calibration window T_calib
    SUSTAIN_PERSISTENCE_FRAMES: int = 5     # hysteresis persistence threshold tau_k
    ENABLE_ONLINE_ADAPTATION: bool = True   # outlier-gated Huber-EMA baseline update
    BASELINE_EMA_GAMMA: float = 0.05        # adaptation learning rate gamma
    ENABLE_OC_EKD: bool = True              # Object-Conditioned Epistemic-Weighted Kinetic Decomp.
    ENABLE_ROBUST_MAD: bool = True          # Median + Normalized MAD calibration (50% breakdown)
    ENABLE_SPATIAL_PEER: bool = True        # Intra-frame Spatial-Peer kinetic outlier Z-score
    FUSION_MODE: str = "noisy_or"           # "noisy_or" (AVSA v2) | "linear" (AVSA v1)
    FLOW_MAX_WIDTH: int = 640               # Aspect-preserving max width for SEA-RAFT inference

    # Canonical Threat Scoring Weights (used in linear ablation; Noisy-OR uses gamma priors)
    THREAT_WEIGHT_PERSON: float = 0.3       # w_p
    THREAT_WEIGHT_MOTION: float = 0.5       # w_m
    THREAT_WEIGHT_UNCERTAINTY: float = 0.2  # w_u

    # GPU / Model
    YOLO_MODEL: str = "yolov8m.pt"       # n / s / m / l / x
    USE_FP16: bool = True                # half-precision on RTX Tensor Cores
    CUDA_DEVICE: int = 0                 # GPU index (0 for single GPU)

    # Storage
    UPLOAD_DIR: str = "uploads"
    OUTPUT_DIR: str = "outputs"
    DATABASE_URL: str = "sqlite+aiosqlite:///./surveillance.db"

    # SMTP (optional)
    SMTP_HOST: str = "smtp.gmail.com"
    SMTP_PORT: int = 587
    SMTP_USER: str = ""
    SMTP_PASS: str = ""
    ALERT_EMAIL: str = ""

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    def ensure_dirs(self):
        Path(self.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
