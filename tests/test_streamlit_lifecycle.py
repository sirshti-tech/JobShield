import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
SUSPICIOUS_DESCRIPTION = (
    "Work from home data entry clerk. Earn 5000 per week guaranteed. No experience necessary. "
    "No interview required. Pay a 99 processing fee to secure the position. "
    "Send bank details, bank password, and OTP for direct deposit."
)


class StreamlitLifecycleTests(unittest.TestCase):
    def open_analysis(self):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=45)
        next(button for button in app.button if "Analyze Job" in button.label).click().run(timeout=45)
        return app

    def analyze_suspicious_posting(self, app):
        description = next(item for item in app.text_area if item.label == "Job Description *")
        description.set_value(SUSPICIOUS_DESCRIPTION)
        next(button for button in app.button if "Analyze Job Posting" in button.label).click().run(timeout=45)

    def test_new_analysis_clears_result_and_form_fields(self):
        app = self.open_analysis()
        self.analyze_suspicious_posting(app)
        self.assertTrue(app.session_state["analysis_complete"])
        self.assertIn("analysis_result", app.session_state)

        next(button for button in app.button if "New Analysis" in button.label).click().run(timeout=45)

        self.assertFalse(app.session_state["analysis_complete"])
        self.assertNotIn("analysis_result", app.session_state)
        self.assertEqual(app.session_state.get("job_description", ""), "")
        self.assertEqual(len(app.exception), 0)

    def test_editing_posting_invalidates_and_navigation_does_not_restore_result(self):
        app = self.open_analysis()
        self.analyze_suspicious_posting(app)
        self.assertIn("analysis_result", app.session_state)

        description = next(item for item in app.text_area if item.label == "Job Description *")
        description.set_value("A different opportunity with a different set of role details.").run(timeout=45)
        self.assertNotIn("analysis_result", app.session_state)
        self.assertFalse(app.session_state["analysis_complete"])

        next(button for button in app.button if "Risk Intelligence" in button.label).click().run(timeout=45)
        self.assertNotIn("analysis_result", app.session_state)
        self.assertEqual(len(app.exception), 0)

    def test_missing_and_short_description_validation(self):
        app = self.open_analysis()
        next(button for button in app.button if "Analyze Job Posting" in button.label).click().run(timeout=45)
        self.assertNotIn("analysis_result", app.session_state)
        self.assertTrue(any("job description" in str(item.value).lower() for item in app.warning))

        description = next(item for item in app.text_area if item.label == "Job Description *")
        description.set_value("Hiring now.").run(timeout=45)
        next(button for button in app.button if "Analyze Job Posting" in button.label).click().run(timeout=45)
        self.assertIn("analysis_result", app.session_state)
        self.assertTrue(any("very short" in gap for gap in app.session_state["analysis_result"]["information_gaps"]))
        self.assertEqual(len(app.exception), 0)

    def test_navigation_pages_render_without_restoring_an_old_result(self):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=45)
        for page in ("Analyze Job", "Risk Intelligence", "How It Works", "About", "Home"):
            button = next(item for item in app.button if item.key == f"nav_{page}")
            button.click().run(timeout=45)
            self.assertEqual(len(app.exception), 0, page)
            self.assertNotIn("analysis_result", app.session_state)

    def test_navigation_preserves_result_only_with_its_original_inputs(self):
        app = self.open_analysis()
        self.analyze_suspicious_posting(app)
        original_result = dict(app.session_state["analysis_result"])

        next(button for button in app.button if button.key == "nav_Risk Intelligence").click().run(timeout=45)
        next(button for button in app.button if button.key == "nav_Analyze Job").click().run(timeout=45)
        self.assertEqual(app.session_state["analysis_result"], original_result)
        self.assertEqual(app.session_state["job_description"], SUSPICIOUS_DESCRIPTION)

        next(item for item in app.text_area if item.label == "Job Description *").set_value("A different posting now replaces those details.").run(timeout=45)
        self.assertNotIn("analysis_result", app.session_state)
        self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
