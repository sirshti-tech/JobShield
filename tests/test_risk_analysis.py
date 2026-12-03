import unittest

from src.risk_analysis import detect_signals


class RiskSignalTests(unittest.TestCase):
    def test_detected_signals_include_source_evidence_and_reason(self):
        details = {
            "job_description": "Pay a registration fee before starting. Earn 5000 per week guaranteed.",
            "contact_details": "Contact us only through WhatsApp. Send bank details and OTP.",
        }
        result = detect_signals(details)
        names = {signal["name"] for signal in result["signals"]}

        self.assertIn("Recruitment or processing fee", names)
        self.assertIn("Specific high-frequency earnings claim", names)
        self.assertIn("Sensitive financial information request", names)
        self.assertIn("Messaging-app-only contact", names)
        for signal in result["signals"]:
            self.assertTrue(signal["source"])
            self.assertTrue(signal["evidence"])
            self.assertTrue(signal["reason"])

    def test_missing_information_is_not_returned_as_a_fraud_signal(self):
        result = detect_signals({"job_description": "Experienced engineer will build and maintain APIs."})
        self.assertEqual(result["signals"], [])
        self.assertIn("Company name/profile not provided", result["information_gaps"])
        self.assertIn("Salary/benefits not provided", result["information_gaps"])

    def test_company_website_is_reported_but_never_verified(self):
        result = detect_signals({
            "company_profile": "Northwind Labs, https://northwind.example/careers",
            "job_description": "A sufficiently detailed role description with responsibilities and experience requirements.",
        })
        self.assertEqual(result["company_website"], "https://northwind.example/careers")
        self.assertIn("Not independently verified", result["company_verification"])

    def test_bare_company_domain_is_detected_but_email_domain_is_not(self):
        result = detect_signals({"company_profile": "Northwind Labs: northwind.example"})
        email_only = detect_signals({"company_profile": "Contact hr@northwind.example"})
        self.assertEqual(result["company_website"], "northwind.example")
        self.assertIsNone(email_only["company_website"])

    def test_short_description_is_an_information_gap_not_a_fraud_signal(self):
        result = detect_signals({"job_description": "We are hiring."})
        self.assertEqual(result["signals"], [])
        self.assertTrue(any("very short" in item for item in result["information_gaps"]))

    def test_conflicting_work_location_claims_include_both_phrases(self):
        result = detect_signals({
            "job_description": "This is a fully remote role, but employees must work at the office.",
        })
        signal = next(item for item in result["signals"] if item["name"] == "Contradictory work-location instructions")
        self.assertIn("fully remote", signal["evidence"])
        self.assertIn("work at the office", signal["evidence"])


if __name__ == "__main__":
    unittest.main()
