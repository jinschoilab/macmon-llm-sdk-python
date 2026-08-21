import unittest
from unittest.mock import patch

from macmon_llmmon._exporter import Exporter


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class ExporterTest(unittest.TestCase):
    def test_flush_sends_bearer_token(self) -> None:
        captured = {}

        def fake_urlopen(request, timeout):
            captured["authorization"] = request.get_header("Authorization")
            captured["timeout"] = timeout
            return _Response()

        exporter = Exporter("http://macmon.test:8280", "ingest-secret")
        exporter._buf = [{"provider": "test", "model": "test-model"}]

        with patch("urllib.request.urlopen", fake_urlopen):
            exporter._flush()

        self.assertEqual(captured["authorization"], "Bearer ingest-secret")
        self.assertEqual(captured["timeout"], 5)


if __name__ == "__main__":
    unittest.main()
