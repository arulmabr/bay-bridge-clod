from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.experiment_utils import save_experiment_results
from src.keyword_utils import KEYWORD_LIST_VERSION


class ExperimentUtilsTest(unittest.TestCase):
    def test_save_experiment_results_adds_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "results.json"
            payload = {"experiment": "smoke", "value": 3}

            save_experiment_results(
                payload,
                output_path,
                generation_params={"temperature": 0.7},
            )

            saved = json.loads(output_path.read_text())
            self.assertEqual(saved["experiment"], "smoke")
            self.assertEqual(saved["value"], 3)
            self.assertIn("_metadata", saved)
            self.assertEqual(
                saved["_metadata"]["keyword_list_version"],
                KEYWORD_LIST_VERSION,
            )
            self.assertEqual(
                saved["_metadata"]["generation_params"],
                {"temperature": 0.7},
            )
            self.assertIn("timestamp", saved["_metadata"])


if __name__ == "__main__":
    unittest.main()
