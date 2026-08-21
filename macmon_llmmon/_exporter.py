import json
import threading
import time
import urllib.request


class Exporter:
    def __init__(self, endpoint: str, token: str = "") -> None:
        self._url = endpoint.rstrip("/") + "/ingest/llm"
        self._token = token
        self._buf: list[dict] = []
        self._lock = threading.Lock()
        self._started = False

    def send(self, record: dict) -> None:
        with self._lock:
            self._buf.append(record)
            if not self._started:
                self._started = True
                threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            time.sleep(3)
            self._flush()

    def _flush(self) -> None:
        with self._lock:
            if not self._buf:
                return
            batch, self._buf = self._buf, []

        try:
            body = json.dumps({"records": batch}).encode()
            headers = {"Content-Type": "application/json"}
            if self._token:
                headers["Authorization"] = "Bearer " + self._token
            req = urllib.request.Request(
                self._url,
                data=body,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception:
            pass
