import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).with_name("streamlit_file.py")


class PortfolioAppTests(unittest.TestCase):
    def setUp(self):
        st.cache_resource.clear()

    def open_demo(self):
        app = AppTest.from_file(str(APP_PATH)).run()
        app.sidebar.radio[0].set_value("Interactive demo").run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_project_pages_do_not_load_models(self):
        with patch("joblib.load", side_effect=AssertionError("Unexpected model load")) as load:
            app = AppTest.from_file(str(APP_PATH)).run()
            self.assertEqual(len(app.exception), 0)
            for section in [
                "Data & exploration", "Technical deep dive",
                "Explainable AI", "Transformers & LLMs",
                "Interactive demo", "Project overview",
            ]:
                app.sidebar.radio[0].set_value(section).run()
                self.assertEqual(len(app.exception), 0, section)
            load.assert_not_called()

    def test_overview_shortcut_opens_demo(self):
        app = AppTest.from_file(str(APP_PATH)).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.sidebar.radio[0].value, "Interactive demo")
        self.assertEqual(len(app.text_area), 1)

    def test_empty_and_punctuation_input_do_not_run_inference(self):
        with patch("joblib.load") as load:
            app = self.open_demo()
            for text in ["   ", "!!! ..."]:
                app.text_area[0].set_value(text)
                app.button[2].click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertGreaterEqual(len(app.warning), 2)
                self.assertNotIn("demo_result", app.session_state)
            load.assert_not_called()

    def model_patches(self, positive):
        binary = Mock()
        binary.predict.return_value = np.array([int(positive)])
        binary.predict_proba.return_value = np.array([[0.2, 0.8] if positive else [0.85, 0.15]])
        multi = Mock()
        multi.predict.return_value = np.array([0])
        multi.predict_proba.return_value = np.array([[0.65, 0.25, 0.04, 0.03, 0.03]])
        encoder = Mock()
        encoder.encode.side_effect = lambda texts: np.ones((len(texts), 384))
        sentence_module = ModuleType("sentence_transformers")
        sentence_module.SentenceTransformer = Mock(return_value=encoder)
        return binary, multi, encoder, sentence_module

    def test_neutral_prediction_stops_before_multiclass(self):
        binary, multi, encoder, sentence_module = self.model_patches(False)
        with (
            patch.dict("sys.modules", {"sentence_transformers": sentence_module}),
            patch("joblib.load", side_effect=[binary, multi]),
        ):
            app = self.open_demo()
            app.text_area[0].set_value("I cooked dinner.")
            app.button[2].click().run(timeout=30)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.metric[0].value, "15.0%")
            self.assertFalse(app.session_state["demo_result"]["detected"])
            multi.predict.assert_not_called()
            encoder.encode.assert_called_once_with(["I cooked dinner."])

    def test_positive_result_keywords_cache_and_navigation(self):
        binary, multi, encoder, sentence_module = self.model_patches(True)
        with (
            patch.dict("sys.modules", {"sentence_transformers": sentence_module}),
            patch("joblib.load", side_effect=[binary, multi]) as load,
        ):
            app = self.open_demo()
            app.text_area[0].set_value("panic scared afraid afraid")
            app.button[2].click().run(timeout=30)
            self.assertEqual(len(app.exception), 0)
            result = app.session_state["demo_result"]
            self.assertEqual(result["predicted_class"], "anxiety")
            self.assertEqual(result["matched_keywords"], ["panic", "scared"])
            self.assertEqual(result["semantic_keywords"], ["afraid"])
            self.assertEqual(result["related_conditions"], {"bpd": 0.25})
            self.assertAlmostEqual(sum(result["confidence_multiclass"].values()), 1)
            app.sidebar.radio[0].set_value("Explainable AI").run()
            app.sidebar.radio[0].set_value("Interactive demo").run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.session_state["demo_result"]["text"], result["text"])
            app.text_area[0].set_value(result["text"])
            app.button[2].click().run(timeout=30)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(binary.predict.call_count, 2)
            self.assertEqual(multi.predict.call_count, 2)
            self.assertEqual(load.call_count, 2)
            self.assertEqual(sentence_module.SentenceTransformer.call_count, 1)
            app.button[0].click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertNotIn("demo_result", app.session_state)
            self.assertIn("cooking dinner", app.text_area[0].value)


if __name__ == "__main__":
    unittest.main()
