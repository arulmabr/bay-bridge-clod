from __future__ import annotations

import unittest

from src.keyword_utils import (
    count_fixation_keywords,
    count_keywords_deduped,
    has_bay_bridge_specific,
    has_golden_gate,
)


class KeywordUtilsTest(unittest.TestCase):
    def test_count_fixation_keywords_uses_canonical_patterns(self) -> None:
        text = "The Bay Bridge sits in San Francisco Bay."
        keyword_count, matched = count_fixation_keywords(text)

        self.assertEqual(keyword_count, 5)
        self.assertEqual(
            matched,
            ["bridge", "bay bridge", "san francisco", "bay"],
        )

    def test_deduped_count_tracks_semantic_groups(self) -> None:
        text = "San Francisco connects to Oakland via the Bay Bridge."
        self.assertEqual(count_keywords_deduped(text), 3)

    def test_specific_landmark_helpers(self) -> None:
        self.assertTrue(has_bay_bridge_specific("Traffic on the Bay Bridge was brutal."))
        self.assertFalse(has_bay_bridge_specific("Traffic on the bridge was brutal."))
        self.assertTrue(has_golden_gate("We drove across the Golden Gate Bridge."))
        self.assertTrue(has_golden_gate("We drove across the Golden Gate."))


if __name__ == "__main__":
    unittest.main()
