import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BASE_DIR.parents[1]

# The web app already uses the project's .env. Keep the standalone checker's
# optional fist.env as a fallback, without overriding the app's settings.
load_dotenv(PROJECT_DIR / ".env", override=False)
load_dotenv(BASE_DIR / "fist.env", override=False)

_openrouter = os.getenv("LLM_PROVIDER", "mock").strip().lower() == "openrouter"
CHECKER_MODEL = os.getenv("CHECKER_MODEL") or (os.getenv("LLM_MODEL") if _openrouter else None)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or (
    os.getenv("OPENROUTER_API_KEY") if _openrouter else None
)
BASE_URL = os.getenv("BASE_URL") or (
    "https://openrouter.ai/api/v1" if _openrouter else None
)
