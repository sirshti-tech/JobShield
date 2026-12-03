import unittest

from src.analysis_state import (
    ANALYSIS_COMPLETE_KEY,
    ANALYSIS_RESULT_KEY,
    INPUT_KEYS,
    INPUT_VALUES_KEY,
    LAST_INPUT_KEY,
    get_current_analysis,
    invalidate_analysis,
    save_analysis,
    start_new_analysis,
)


def example_fields():
    return {key: "" for key in INPUT_KEYS} | {
        "job_title": "Software Engineer",
        "job_description": "Build software with an experienced engineering team.",
    }


class AnalysisStateTests(unittest.TestCase):
    def test_result_is_only_current_for_exact_input_snapshot(self):
        state = {}
        fields = example_fields()
        result = {"prediction": 0, "fraud_probability": 0.1}
        save_analysis(state, fields, result)

        self.assertIs(get_current_analysis(state, fields), result)
        changed = dict(fields, job_description="A different posting")
        self.assertIsNone(get_current_analysis(state, changed))
        self.assertNotIn(ANALYSIS_RESULT_KEY, state)
        self.assertFalse(state[ANALYSIS_COMPLETE_KEY])

    def test_input_change_invalidates_without_clearing_current_input(self):
        state = {}
        fields = example_fields()
        save_analysis(state, fields, {"prediction": 1})
        invalidate_analysis(state)

        self.assertNotIn(ANALYSIS_RESULT_KEY, state)
        self.assertNotIn(LAST_INPUT_KEY, state)
        self.assertEqual(state[INPUT_VALUES_KEY]["job_title"], fields["job_title"])
        self.assertFalse(state[ANALYSIS_COMPLETE_KEY])

    def test_new_analysis_clears_result_and_every_input_but_not_navigation(self):
        state = example_fields()
        state["navigation"] = "Analyze Job"
        save_analysis(state, state.copy(), {"prediction": 1})
        start_new_analysis(state)

        self.assertNotIn(ANALYSIS_RESULT_KEY, state)
        self.assertNotIn(LAST_INPUT_KEY, state)
        self.assertNotIn(INPUT_VALUES_KEY, state)
        self.assertFalse(state[ANALYSIS_COMPLETE_KEY])
        self.assertEqual(state["navigation"], "Analyze Job")
        self.assertTrue(all(key not in state for key in INPUT_KEYS))

    def test_start_new_analysis_is_safe_to_repeat(self):
        state = {}
        start_new_analysis(state)
        start_new_analysis(state)
        self.assertFalse(state[ANALYSIS_COMPLETE_KEY])

    def test_input_snapshot_can_restore_widgets_after_navigation(self):
        state = {}
        fields = example_fields()
        save_analysis(state, fields, {"prediction": 0})
        for key in INPUT_KEYS:
            state.pop(key, None)

        from src.analysis_state import restore_input_values
        restore_input_values(state)

        self.assertEqual(state["job_description"], fields["job_description"])
        self.assertIsNotNone(get_current_analysis(state, fields))


if __name__ == "__main__":
    unittest.main()
