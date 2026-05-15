from __future__ import annotations

import unittest

import src


class SrcInitTest(unittest.TestCase):
    def test_lightweight_exports_are_available(self) -> None:
        self.assertTrue(callable(src.detect_device))
        self.assertTrue(callable(src.count_fixation_keywords))
        self.assertTrue(callable(src.extract_chat_response_text))

    def test_lazy_feature_analysis_export_is_resolvable(self) -> None:
        try:
            model_manager = src.ModelManager
        except ImportError as exc:
            self.assertIn("src.feature_analysis", str(exc))
        else:
            self.assertTrue(callable(model_manager))


if __name__ == "__main__":
    unittest.main()
