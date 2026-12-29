"""Offline smoke tests for answer cleaning, attachment parsing, and YouTube ID extraction."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import clean_answer
from tools import extract_youtube_video_id, read_attachment


class TestHelpers(unittest.TestCase):
    def test_clean_answer_strips_prefixes_and_formatting(self) -> None:
        self.assertEqual(clean_answer("FINAL ANSWER: 42"), "42")
        self.assertEqual(clean_answer("Final Answer: Paris."), "Paris")
        self.assertEqual(clean_answer('**`apple, banana`**'), "apple, banana")
        self.assertEqual(clean_answer('```text\nhello world\n```'), "hello world")
        self.assertEqual(clean_answer('"John Smith"'), "John Smith")
        self.assertEqual(clean_answer("Dr."), "Dr.")
        self.assertEqual(clean_answer("3.14"), "3.14")
        self.assertEqual(clean_answer("a\nb\nc"), "a b c")

    def test_extract_youtube_video_id(self) -> None:
        vid = "dQw4w9WgXcQ"
        self.assertEqual(extract_youtube_video_id(vid), vid)
        self.assertEqual(
            extract_youtube_video_id(f"https://www.youtube.com/watch?v={vid}&t=10s"),
            vid,
        )
        self.assertEqual(extract_youtube_video_id(f"https://youtu.be/{vid}"), vid)
        self.assertEqual(
            extract_youtube_video_id(f"https://www.youtube.com/shorts/{vid}"), vid
        )
        self.assertEqual(
            extract_youtube_video_id(f"https://www.youtube.com/embed/{vid}"), vid
        )
        with self.assertRaises(ValueError):
            extract_youtube_video_id("https://example.com/not-a-video")

    def test_read_attachment_text_csv_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            txt_path = Path(tmp) / "note.txt"
            txt_path.write_text("Hello GAIA", encoding="utf-8")
            self.assertIn("Hello GAIA", read_attachment(str(txt_path)))

            json_path = Path(tmp) / "data.json"
            json_path.write_text(json.dumps({"answer": 7}), encoding="utf-8")
            self.assertIn('"answer": 7', read_attachment(str(json_path)))

            csv_path = Path(tmp) / "table.csv"
            csv_path.write_text("item,count\napples,3\npears,5\n", encoding="utf-8")
            csv_out = read_attachment(str(csv_path))
            self.assertIn("apples", csv_out)
            self.assertIn("5", csv_out)

    def test_read_attachment_missing_file(self) -> None:
        result = read_attachment("does_not_exist_12345.txt")
        self.assertIn("File not found", result)


if __name__ == "__main__":
    unittest.main()
