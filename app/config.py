import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")
MAX_BOT_TOKEN = os.getenv("MAX_BOT_TOKEN")
MAX_CHAT_ID = os.getenv("MAX_CHAT_ID")

ANONYMIZE_PHONES = True
ANONYMIZE_PERSONS = False

PERSON_ENGINE = "spacy"
PERSON_MODEL_NAME = "ru_core_news_lg"

PHONE_DEFAULT_REGION = "RU"
PHONE_LENIENCY = 1


database_path = Path(os.getenv("DATABASE_PATH", str(BASE_DIR / "data" / "orders.db")))

DATABASE_PATH = (
    database_path if database_path.is_absolute() else BASE_DIR / database_path
).resolve()

DATABASE_TIMEOUT = 30


ASSIGNMENT_CUTOFF_MINUTES = 30

MESSAGE_MAX_ATTEMPTS = 3
MESSAGE_RETRY_DELAY_SECONDS = 60
RECOVERY_BATCH_SIZE = 50
