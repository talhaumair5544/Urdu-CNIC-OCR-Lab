"""Synthetic only: verify Ollama Windows Go/GIN log formats and private-data hiding."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ollama_windows_log_doctor import (
    extract_log_timestamp, classify_line, safe_event, summarize_logs,
)

NOW = datetime(2026,11,22,10,0,0,tzinfo=timezone.utc)


class OllamaGinLogFormatTests(unittest.TestCase):
    def test_gin_timestamp_and_http_chat_500(self):
        entry = (
            '[GIN] 2026/11/22 - 09:31:02 | 500 | 6.29s | '
            '127.0.0.1 | POST "/api/chat"'
        )
        event = safe_event(entry, now=NOW, hours=24)
        self.assertIsNotNone(event)
        self.assertEqual(event["format"], "GIN_ACCESS")
        self.assertEqual(event["date"], "2026-11-22")
        self.assertEqual(event["when"], "09:31:02")
        self.assertEqual(event["severity"], "HTTP_ERROR")
        self.assertIn("HTTP_500", event["categories"])
        self.assertIn("HTTP_CHAT_500", event["categories"])
        self.assertNotIn("VISION_ENCODER", event["categories"])

    def test_gin_http_200_not_marked_error(self):
        entry = (
            '[GIN] 2026/11/22 - 09:31:02 | 200 | 0.004s | '
            '127.0.0.1 | GET "/api/tags"'
        )
        self.assertIsNone(safe_event(entry, now=NOW, hours=24))

    def test_gin_older_than_24_hours_excluded(self):
        entry = (
            '[GIN] 2026/11/20 - 09:31:02 | 500 | 6.29s | '
            '127.0.0.1 | POST "/api/chat"'
        )
        self.assertIsNone(safe_event(entry, now=NOW, hours=24))

    def test_go_iso_error_still_parsed_and_runner_classified(self):
        entry = (
            'time=2026-11-22T09:33:01.333Z level=ERROR '
            'source=routes.go:2906 msg="chat prompt error" '
            'error="wsarecv: an existing connection was forcibly closed"'
        )
        event=safe_event(entry, now=NOW, hours=24)
        self.assertEqual(event["format"], "OLLAMA_TIME")
        self.assertEqual(event["severity"], "ERROR")
        self.assertIn("RUNNER_EXIT",event["categories"])

    def test_go_http_status_500_classified_as_access_status(self):
        entry=(
            'time=2026-11-22T09:30:00Z level=ERROR '
            'http.status=500 http.path=/api/chat error="unknown runtime failure"'
        )
        event=safe_event(entry, now=NOW, hours=24)
        self.assertIn("HTTP_500", event["categories"])
        self.assertIn("HTTP_CHAT_500", event["categories"])
        self.assertNotIn("VISION_ENCODER",event["categories"])

    def test_iso_timestamp_elsewhere_when_time_key_absent(self):
        entry='warn 2026-11-22T09:25:00Z failed to initialize vision tower'
        event=safe_event(entry, now=NOW, hours=24)
        self.assertEqual(event["format"], "ISO_OTHER")
        self.assertIn("VISION_ENCODER",event["categories"])

    def test_prediction_aborted_detected_without_raw_error(self):
        entry=(
            'time=2026-11-22T09:30:00Z level=ERROR '
            'msg="prediction aborted, token repeat limit reached"'
        )
        event=safe_event(entry, now=NOW, hours=24)
        self.assertIn("PREDICTION_ABORTED",event["categories"])
        self.assertNotIn("prediction aborted",str(event))

    def test_unknown_time_not_counted_as_confirmed_recent(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"server.log"
            path.write_text(
                'level=ERROR msg="runtime unknown"\n'
                '[GIN] 2026/11/22 - 09:31:02 | 500 | 6.29s | '
                '127.0.0.1 | POST "/api/chat"\n',
                encoding="utf-8",
            )
            report=[]
            result=summarize_logs(
                [path], hours=24, now=NOW,
                output=lambda *a: report.append(" ".join(map(str,a))),
            )
            text="\n".join(report)
            self.assertEqual(result,0)
            self.assertIn("Dated events within window: 1",text)
            self.assertIn("UNKNOWN_FORMAT=1",text)
            self.assertIn("GIN_ACCESS=1",text)
            self.assertIn("HTTP_CHAT_500",text)
            self.assertNotIn("127.0.0.1 | POST",text)

    def test_gin_http_500_secret_path_not_printed(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"server.log"
            path.write_text(
                '[GIN] 2026/11/22 - 09:31:02 | 500 | 6.29s | '
                '127.0.0.1 | POST "/api/chat" '
                'secret=C:\\SyntheticSecret\\some_private_id.png\n',
                encoding="utf-8",
            )
            messages=[]
            summarize_logs(
                [path], hours=24, now=NOW,
                output=lambda *a: messages.append(" ".join(map(str,a))),
            )
            text="\n".join(messages)
            self.assertIn("HTTP_500",text)
            self.assertNotIn("SyntheticSecret",text)
            self.assertNotIn("some_private_id.png",text)

if __name__ == "__main__":
    unittest.main()
