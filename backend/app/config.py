"""Settings that come from the environment. Everything else lives in the database."""

import os
from pathlib import Path

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/models")).resolve()
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data")).resolve()
STATIC_DIR = Path(os.environ.get("STATIC_DIR", "/app/static")).resolve()

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

# Optional: scores from Artificial Analysis. Off without a key, which can also be saved in Settings.
AA_ENDPOINT = os.environ.get("AA_ENDPOINT", "https://artificialanalysis.ai/api/v2").rstrip("/")
AA_API_KEY = os.environ.get("AA_API_KEY", "").strip()

# Optional: create the first admin on boot instead of using the setup screen.
ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "").strip()
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")

# Optional: the address to put in share links, e.g. https://models.example.com
PUBLIC_URL = os.environ.get("PUBLIC_URL", "").rstrip("/")

# Unfinished downloads stay on the models volume, so finishing one is a rename and not a copy.
WORK_DIR = MODELS_DIR / ".modelvault"
PARTIAL_DIR = WORK_DIR / "partial"

SESSION_DAYS = 30
VERSION = os.environ.get("MODELVAULT_VERSION", "dev")  # set when the image is built
