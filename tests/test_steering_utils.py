from __future__ import annotations

import unittest

from src.steering_utils import (
    annotate_keyword_counts,
    extract_chat_response_text,
    extract_completion_response_text,
    summarize_fixation_by_condition,
)


class SteeringUtilsTest(unittest.TestCase):
    def test_extract_chat_response_prefers_chat_template(self) -> None:
        section = {
            "chatTemplate": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "San Francisco Bay"},
            ]
        }
        self.assertEqual(extract_chat_response_text(section), "San Francisco Bay")

    def test_extract_chat_response_falls_back_to_raw(self) -> None:
        section = {
            "raw": "<start_of_turn>user\nHi<end_of_turn><start_of_turn>model\nBay Bridge<end_of_turn>"
        }
        self.assertEqual(extract_chat_response_text(section), "Bay Bridge")

    def test_extract_completion_response_handles_dict_and_string(self) -> None:
        self.assertEqual(
            extract_completion_response_text({"raw": "Oakland"}),
            "Oakland",
        )
        self.assertEqual(extract_completion_response_text("Marin"), "Marin")

    def test_annotate_and_summarize_fixation(self) -> None:
        records = [
            {"strength": 0, "steered_text": "plain text"},
            {"strength": 0, "steered_text": "Bay Bridge"},
            {"strength": 10, "steered_text": "San Francisco Bay"},
        ]

        annotate_keyword_counts(records, response_key="steered_text")
        summary = summarize_fixation_by_condition(records, "strength")

        self.assertEqual(records[0]["keyword_count"], 0)
        self.assertEqual(records[1]["keyword_count"], 3)
        self.assertEqual(records[2]["keyword_count"], 2)

        self.assertEqual(
            summary,
            [
                {
                    "condition": 0,
                    "num_responses": 2,
                    "fixated_count": 1,
                    "fixation_rate": 0.5,
                    "avg_keyword_count": 1.5,
                    "max_keyword_count": 3,
                },
                {
                    "condition": 10,
                    "num_responses": 1,
                    "fixated_count": 1,
                    "fixation_rate": 1.0,
                    "avg_keyword_count": 2.0,
                    "max_keyword_count": 2,
                },
            ],
        )


if __name__ == "__main__":
    unittest.main()
