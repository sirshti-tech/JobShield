import unittest
from pathlib import Path

import joblib

from src.analysis_state import INPUT_KEYS
from src.prediction import analyze_posting


BASE_DIR = Path(__file__).resolve().parents[1]


class SavedModelPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(BASE_DIR / "models" / "jobshield_model.pkl")
        cls.vectorizer = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.pkl")
        cls.threshold = float(joblib.load(BASE_DIR / "models" / "threshold.pkl"))

    def fields(self, **values):
        return {key: "" for key in INPUT_KEYS} | values

    def test_legitimate_style_posting_returns_actual_below_threshold_score(self):
        fields = self.fields(
            job_title="Software Engineer",
            company_profile="Acme Systems",
            job_description=(
                "Acme Systems is hiring a software engineer to build reliable cloud services. "
                "Full-time position with a transparent interview process, standard salary, paid leave, "
                "and health insurance. Apply through the company careers page."
            ),
            candidate_requirements="Python, distributed systems, and three years of experience.",
        )
        result = analyze_posting(fields, self.model, self.vectorizer, self.threshold)

        self.assertEqual(result["prediction"], 0)
        self.assertLess(result["fraud_probability"], self.threshold)
        self.assertAlmostEqual(result["fraud_probability"] + result["legitimate_probability"], 1.0, places=6)
        self.assertFalse(result["model_probability_calibrated"])

    def test_suspicious_posting_returns_threshold_result_and_evidence(self):
        fields = self.fields(
            job_title="Remote Data Entry Clerk",
            company_profile="Quick Work Opportunities",
            job_description=(
                "Work from home data entry clerk. Earn 5000 per week guaranteed. No experience necessary. "
                "No interview required. Pay a 99 processing fee to secure the position. "
                "Send bank details, bank password, and OTP for direct deposit."
            ),
        )
        result = analyze_posting(fields, self.model, self.vectorizer, self.threshold)
        names = {signal["name"] for signal in result["signals"]}

        self.assertEqual(result["prediction"], int(result["fraud_probability"] >= self.threshold))
        self.assertGreaterEqual(result["fraud_probability"], self.threshold)
        self.assertTrue({
            "Recruitment or processing fee",
            "Specific high-frequency earnings claim",
            "Sensitive financial information request",
            "Hiring without an interview",
        }.issubset(names))
        snippets = [signal["evidence"].strip("…") for signal in result["signals"] if signal["source"] == "Job description"]
        self.assertTrue(all(snippet in fields["job_description"] for snippet in snippets))

    def test_empty_text_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_posting(self.fields(), self.model, self.vectorizer, self.threshold)


if __name__ == "__main__":
    unittest.main()
