"""Synthetic-only tests: Ollama Windows log doctor never prints private logs."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ollama_windows_log_doctor import (
    SERVER_LOG_NAME, candidate_log_directories, classify_line,
    list_server_logs, read_tail, safe_event, summarize_logs,
)


class WindowsOllamaLogDoctorTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 22, 9, 30, 0, tzinfo=timezone.utc)

    def test_detects_memory_problem_without_raw_message(self):
        kinds = classify_line(
            'time=2026-11-22T09:01:00Z level=ERROR msg="out of memory" '
            'path=C:\\Users\\SomePerson\\Private_CNICS'
        )
        self.assertIn("OUT_OF_MEMORY", kinds)
        self.assertNotIn("SomePerson", str(kinds))

    def test_detects_vision_encoder_and_model_load_separately(self):
        self.assertIn("VISION_ENCODER", classify_line("level=ERROR mmproj image encoder failed"))
        self.assertIn("MODEL_LOAD", classify_line("level=ERROR unable to load model"))
        self.assertNotIn("VISION_ENCODER", classify_line("level=ERROR generic image text"))

    def test_detects_runner_exit_and_windows_forced_socket(self):
        kinds=classify_line("level=ERROR runner unexpectedly terminated wsarecv connection reset")
        self.assertIn("RUNNER_EXIT", kinds)

    def test_events_keep_only_safe_technical_fields(self):
        raw=(
            'time=2026-11-22T09:01:00Z level=ERROR '
            'msg="mmproj failed" path=C:\\Users\\Sensitive\\secret_id.png '
            'prompt="confidential 12345-1234567-8"'
        )
        event=safe_event(raw, now=self.now, hours=2)
        self.assertEqual(event["when"], "09:01:00")
        self.assertEqual(event["severity"], "ERROR")
        self.assertIn("VISION_ENCODER",event["categories"])
        self.assertEqual(len(event["fingerprint"]),12)
        self.assertNotIn("Sensitive",str(event))
        self.assertNotIn("12345",str(event))
        self.assertNotIn("secret_id",str(event))

    def test_older_events_excluded(self):
        old='time=2026-11-20T09:00:00Z level=ERROR msg="mmproj failed"'
        self.assertIsNone(safe_event(old, now=self.now, hours=24))

    def test_future_events_excluded(self):
        future='time=2026-12-22T09:00:00Z level=ERROR msg="cuda error"'
        self.assertIsNone(safe_event(future, now=self.now, hours=24))

    def test_info_line_ignored_even_if_contains_keyword(self):
        info='time=2026-11-22T09:00:00Z level=INFO msg="loading model in cuda"'
        self.assertIsNone(safe_event(info, now=self.now, hours=24))

    def test_unknown_error_does_not_echo_pii(self):
        raw='time=2026-11-22T09:00:00Z level=ERROR secret=C:\\person\\private.png'
        event=safe_event(raw, now=self.now, hours=24)
        self.assertEqual(event["categories"],("UNCLASSIFIED_SERVER_EVENT",))
        self.assertNotIn("person",str(event))

    def test_file_discovery_only_server_rotation_logs(self):
        with TemporaryDirectory() as d:
            folder=Path(d)/"Ollama"
            folder.mkdir()
            for name in ("server.log","server-1.log","user-private.log","README.txt"):
                (folder/name).write_text("synthetic")
            paths=list_server_logs([folder])
            names={p.name for p in paths}
            self.assertEqual(names,{"server.log","server-1.log"})
            self.assertTrue(SERVER_LOG_NAME.fullmatch("server-99.log"))
            self.assertFalse(SERVER_LOG_NAME.fullmatch("private.log"))

    def test_paths_can_be_derived_from_different_registered_user_folder(self):
        with TemporaryDirectory() as d:
            current=Path(d)/"Current"/"AppData"/"Local"
            registered=Path(d)/"Other"/"AppData"/"Local"
            paths=candidate_log_directories(str(current),[registered])
            self.assertIn(current/"Ollama",paths)
            self.assertIn(registered/"Ollama",paths)

    def test_summary_never_leaks_raw_paths_prompts_or_numbers(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"server.log"
            path.write_text(
                'time=2026-11-22T09:00:00Z level=ERROR '
                'msg="vision encoder failed" '
                'path=C:\\Sensitive\\Secret_Identity.png '
                'ocr="01234-1234567-8"\n',
                encoding="utf-8",
            )
            output=[]
            status=summarize_logs(
                [path],hours=24,now=self.now,
                output=lambda *a: output.append(" ".join(map(str,a))),
            )
            lines="\n".join(output)
            self.assertEqual(status,0)
            self.assertIn("VISION_ENCODER",lines)
            # Check the actual synthetic leaked path, not a harmless English word.
            self.assertNotIn("path=C:\\Sensitive\\Secret_Identity.png", lines)
            self.assertNotIn("Secret_Identity",lines)
            self.assertNotIn("01234-1234567-8",lines)
            self.assertNotIn(str(path),lines)

    def test_missing_logs_gives_safe_instruction(self):
        output=[]
        result=summarize_logs([],hours=24,now=self.now,
                              output=lambda *a: output.append(str(a)))
        self.assertEqual(result,2)
        self.assertIn("NO_SERVER_LOG_FOUND","\n".join(output))

    def test_tail_bounded_and_discards_partial_line(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"server.log"
            path.write_bytes(
                b"SECRET_PARTIAL_TEXT\n"
                + b"time=2026-11-22T09:00:00Z level=ERROR mmproj failed\n"
            )
            lines=read_tail(path,limit_bytes=55)
            self.assertNotIn("SECRET_PARTIAL_TEXT","\n".join(lines))
            self.assertIn("mmproj failed","\n".join(lines))


if __name__ == "__main__":
    unittest.main()
