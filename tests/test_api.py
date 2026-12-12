import unittest

from backend.app.main import app
from backend.app.api.v1 import _metrics_tables


class ApiSmokeTests(unittest.TestCase):
    def test_application_exposes_required_openapi_routes(self):
        spec = app.openapi()
        expected = {
            "/api/v1/health", "/api/v1/stations", "/api/v1/sensor/complete",
            "/api/v1/predictions/{species}", "/api/v1/monitoring/analyze",
            "/api/v1/forecast", "/api/v1/records", "/api/v1/metrics", "/api/v1/models",
        }
        self.assertTrue(expected.issubset(set(spec["paths"])))
        self.assertEqual(spec["info"]["version"], "1.0.0")

    def test_evaluation_matrices_and_feature_importance_are_available(self):
        metrics = _metrics_tables()
        self.assertEqual(len(metrics["hk_temporal_confusion_matrix"]), 9)
        self.assertEqual(len(metrics["oyster_confusion_matrix"]), 9)
        self.assertEqual(len(metrics["cobia_confusion_matrix"]), 9)
        self.assertTrue(metrics["hk_baseline_feature_importance"])


if __name__ == "__main__":
    unittest.main()
