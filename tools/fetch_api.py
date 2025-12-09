# tools/fetch_api.py

import os
import requests
from typing import Optional

# Absolute import from the project root (config.py sits next to api_agent_main.py)
from config import API_BASE_URL, API_TOKEN

class FetchApi:
    def __init__(self, base_url: str = API_BASE_URL, token: str = API_TOKEN):
        self.base_url = base_url
        self.token = token

    def _headers(self):
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def get(self, path: str, params: Optional[dict] = None) -> dict:
        url = f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"
        resp = requests.get(url, params=params, headers=self._headers(), timeout=10)
        resp.raise_for_status()
        return resp.json()

    def post(self, path: str, json: Optional[dict] = None) -> dict:
        url = f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"
        resp = requests.post(url, json=json, headers=self._headers(), timeout=10)
        resp.raise_for_status()
        return resp.json()
