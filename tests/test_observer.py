import json
import tempfile
import unittest
from pathlib import Path

from runtime.notebook import history


class ObserverHistoryTests(unittest.TestCase):
    def test_independent_readers_follow_a_live_log_across_unicode_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            log = folder / "worker.log"
            text = "x" * 16383 + "🟢" + " resumed\n"
            log.write_text(text)
            first = history(folder, {"stream": "log"})
            self.assertTrue(first["has_more"])
            self.assertEqual(first, history(folder, {"stream": "log"}))
            second = history(folder, {"stream": "log", "cursor": first["cursor"]})
            self.assertEqual(first["text"] + second["text"], text)
            self.assertFalse(second["has_more"])
            with log.open("a") as stream:
                stream.write("completed\n")
            last = history(folder, {"stream": "log", "cursor": second["cursor"]})
            self.assertEqual(last["text"], "completed\n")
            self.assertEqual(last["cursor"], log.stat().st_size)

    def test_reader_can_fetch_events_beyond_the_dashboard_window(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            contents = "".join(json.dumps({"step": n}) + "\n" for n in range(4050))
            (folder / "events.jsonl").write_text(contents)
            parts = []
            cursor = 0
            while True:
                page = history(folder, {"cursor": cursor})
                self.assertGreater(page["cursor"], cursor)
                parts.append(page["text"])
                cursor = page["cursor"]
                if not page["has_more"]:
                    break
            self.assertEqual("".join(parts), contents)
