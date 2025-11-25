# api_client.py

import time
import requests
from requests.exceptions import RequestException
import json
import ast

class GridWorldAPI:
    BASE = "https://www.notexponential.com/aip2pgaming/api/rl"
    GW_URL = f"{BASE}/gw.php"
    SCORE_URL = f"{BASE}/score.php"

    def __init__(self, api_key: str, team_id: str, user_id: str,):
        self.team_id = team_id
        self.headers = {
            "x-api-key": api_key,
            "userId":    user_id,
            "User-Agent":"curl/8.10.1",
            "Content-Type":"application/x-www-form-urlencoded"
        }

    MAX_RETRIES = 10
    RETRY_DELAY = 5  # seconds

    def _post(self, url: str, payload: dict):
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                resp = requests.post(url, headers=self.headers, data=payload, timeout=10)
                resp.raise_for_status()
                return resp.json()
            except RequestException as e:
                print(f"[Warning] POST to {url} failed (attempt {attempt}/{self.MAX_RETRIES}): {e}")
                if attempt == self.MAX_RETRIES:
                    raise RuntimeError(f"POST failed after {self.MAX_RETRIES} attempts: {e}")
                time.sleep(self.RETRY_DELAY)

    def _get(self, url: str, params: dict):
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                resp = requests.get(url, headers=self.headers, params=params, timeout=10)
                resp.raise_for_status()
                return resp.json()
            except RequestException as e:
                print(f"[Warning] GET from {url} failed (attempt {attempt}/{self.MAX_RETRIES}): {e}")
                if attempt == self.MAX_RETRIES:
                    raise RuntimeError(f"GET failed after {self.MAX_RETRIES} attempts: {e}")
                time.sleep(self.RETRY_DELAY)

    def _parse_state(self, raw):
        # raw might be a dict already
        if not isinstance(raw, str):
            return raw
        # format "y:x"
        if ":" in raw:
            y, x = raw.split(":", 1)
            if y.isdigit() and x.isdigit():
                return {"x": int(x), "y": int(y)}
        # try JSON
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            raise RuntimeError(f"Unrecognized state format: {raw!r}")

    def get_location(self):
        data = self._get(self.GW_URL, {"type":"location","teamId":self.team_id})
        if data.get("code") != "OK":
            raise RuntimeError(f"location failed: {data.get('message')}")
        raw = data["state"]
        # state might come as "y:x" string or a dict
        if isinstance(raw, str) and ":" in raw:
            y,x = raw.split(":",1)
            raw = {"x":int(x), "y":int(y)}
        return data["world"], raw

    def enter_world(self, world_id: int):
        data = self._post(self.GW_URL, {
            "type":    "enter",
            "teamId":  self.team_id,
            "worldId": world_id
        })
        if data.get("code") != "OK":
            raise RuntimeError(f"Enter world {world_id} failed: {data.get('message')}")
        return data["runId"]

    def make_move(self, world_id: int, move: str):
        data = self._post(self.GW_URL, {
            "type":    "move",
            "teamId":  self.team_id,
            "worldId": world_id,
            "move":    move
        })
        if data.get("code") != "OK":
            raise RuntimeError(f"Move {move} failed: {data.get('message')}")
        new_state = self._parse_state(data["newState"])
        return data["reward"], new_state

    def get_score(self):
        data = self._get(self.SCORE_URL, {"type":"score","teamId":self.team_id})
        if data.get("code") != "OK":
            raise RuntimeError(f"Score fetch failed: {data.get('message')}")
        return data["score"]