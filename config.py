import os
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL","")
API_TOKEN = os.getenv("API_TOKEN", "")