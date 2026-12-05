import os
import unittest

# Must be set BEFORE the app is loaded, so tests never clash with a running app on port 8000
os.environ["METRICS_PORT"] = "0"   # 0 = pick any free port
os.environ["MODEL_SOURCE"] = "local"

from prometheus_client import REGISTRY
from streamlit.testing.v1 import AppTest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_PATH = os.path.join(ROOT_DIR, "app", "app.py")

POSITIVE = "An outstanding film, brilliant acting and a wonderful story. I loved it."
NEGATIVE = "Terrible movie, boring plot and awful acting. A complete waste of time."


def metric(name, labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def texts(elements):
    return " ".join(el.value for el in elements).lower()


class StreamlitAppTests(unittest.TestCase):

    def run_app(self, review=None, click=True):
        try:
            at = AppTest.from_file(APP_PATH, default_timeout=120)  # first model load can be slow
            at.run()
            if review is not None:
                at.text_area[0].input(review)
            if click:
                at.button[0].click()
            at.run()
            return at
        except Exception as e:
            self.fail(f"App run failed: {e}")

    def test_home_page_loads(self):
        at = self.run_app(click=False)
        self.assertEqual(len(at.exception), 0, "App raised an exception on load")
        self.assertEqual(len(at.error), 0, "App showed an error on load (model not loaded?)")
        self.assertIn("sentiment", texts(at.title))
        self.assertEqual(len(at.text_area), 1)
        self.assertEqual(at.button[0].label, "Predict")

    def test_positive_review(self):
        at = self.run_app(POSITIVE)
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.success), 1, "Expected a green 'Positive' result")
        self.assertIn("positive", texts(at.success))

    def test_negative_review(self):
        at = self.run_app(NEGATIVE)
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 1, "Expected a red 'Negative' result")
        self.assertIn("negative", texts(at.error))

    def test_result_is_one_of_known_labels(self):
        at = self.run_app("It was a movie.")
        self.assertEqual(len(at.exception), 0)
        shown = texts(at.success) + texts(at.error) + texts(at.info)
        self.assertTrue(
            any(label in shown for label in ("positive", "negative", "uncertain")),
            "Response should contain Positive, Negative or Uncertain",
        )

    def test_empty_input_shows_warning(self):
        at = self.run_app("   ")
        self.assertEqual(len(at.exception), 0)
        self.assertIn("please enter a review", texts(at.warning))

    def test_metrics_are_recorded(self):
        before = metric("app_request_count_total", {"status": "success"})
        before_pos = metric("model_prediction_count_total", {"prediction": "positive"})
        at = self.run_app(POSITIVE)
        self.assertEqual(len(at.exception), 0)
        after = metric("app_request_count_total", {"status": "success"})
        after_pos = metric("model_prediction_count_total", {"prediction": "positive"})
        self.assertEqual(after, before + 1)
        self.assertEqual(after_pos, before_pos + 1)


if __name__ == "__main__":
    unittest.main()