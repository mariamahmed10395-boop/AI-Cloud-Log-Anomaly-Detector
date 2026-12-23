"""Streamlit AppTest verification across all pages and interactive flows."""

from __future__ import annotations

import unittest

from streamlit.testing.v1 import AppTest

from config import MODEL_MODE
from models.predictor import get_available_models


class TestStreamlitAppPages(unittest.TestCase):
    def test_application_initializes_from_configured_mode(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["model_mode"], MODEL_MODE)
        self.assertEqual(at.session_state["selected_model"], get_available_models(MODEL_MODE)[0])
        if MODEL_MODE == "real":
            self.assertIsNone(at.session_state["latest_batch"])

    def test_real_model_selection_has_no_success_verification_box(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        at.sidebar.button(key="nav_Log Analysis").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.selectbox(key="log_analysis_model_select").label, "Select Detection Model")
        self.assertEqual(len(at.success), 0)

    def test_all_six_pages_render_without_exception(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        self.assertFalse(at.exception, msg=f"Overview raised exception: {at.exception}")

        nav_keys = [
            "nav_Overview",
            "nav_Log Analysis",
            "nav_Detection Results",
            "nav_Anomaly Details",
            "nav_Model Performance",
            "nav_Settings",
        ]
        for key in nav_keys:
            at.sidebar.button(key=key).click().run()
            self.assertFalse(at.exception, msg=f"Page {key} raised exception: {at.exception}")

    def test_load_sample_and_run_all_demo_models_and_filter_results(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        at.sidebar.button(key="nav_Settings").click().run()
        at.radio[0].set_value("demo").run()
        self.assertEqual(at.session_state["model_mode"], "demo")

        for model_name in ["Demo LSTM", "Demo BiLSTM", "Demo LSTM Autoencoder"]:
            at.sidebar.button(key="nav_Log Analysis").click().run()
            at.selectbox(key="log_analysis_model_select").select(model_name).run()
            at.button(key="btn_load_sample_manual").click().run()
            at.button(key="btn_analyze_manual").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["latest_batch"].model_name, model_name)

        # Navigate to Detection Results and verify filtering works without errors
        at.sidebar.button(key="nav_Detection Results").click().run()
        self.assertFalse(at.exception)
        at.selectbox[0].select("Anomaly").run()
        self.assertFalse(at.exception)

        # Navigate to Anomaly Details and verify inspection renders cleanly
        at.sidebar.button(key="nav_Anomaly Details").click().run()
        self.assertFalse(at.exception)

    def test_settings_real_mode_toggle_reports_installed_artifacts(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        at.sidebar.button(key="nav_Settings").click().run()
        self.assertFalse(at.exception)

        at.radio[0].set_value("real").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["model_mode"], "real")
        self.assertEqual(len(at.warning), 0)
        at.sidebar.button(key="nav_Model Performance").click().run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main(verbosity=2)
