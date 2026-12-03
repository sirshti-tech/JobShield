"""Pure helpers for keeping Streamlit analysis results tied to their inputs."""

from collections.abc import Mapping, MutableMapping


ANALYSIS_RESULT_KEY = "analysis_result"
LAST_INPUT_KEY = "last_analyzed_input"
ANALYSIS_COMPLETE_KEY = "analysis_complete"
INPUT_VALUES_KEY = "analysis_input_values"

INPUT_KEYS = (
    "job_title",
    "company_profile",
    "job_description",
    "candidate_requirements",
    "salary_details",
    "contact_details",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "job_function",
)


def input_signature(fields: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    """Return a stable, exact snapshot of all submitted fields."""
    return tuple((key, str(fields.get(key, "") or "")) for key in INPUT_KEYS)


def initialize_analysis_state(state: MutableMapping) -> None:
    """Initialize lifecycle flags without overwriting an active result."""
    state.setdefault(ANALYSIS_COMPLETE_KEY, False)


def invalidate_analysis(state: MutableMapping) -> None:
    """Remove the result snapshot while preserving current user input."""
    state.pop(ANALYSIS_RESULT_KEY, None)
    state.pop(LAST_INPUT_KEY, None)
    state[ANALYSIS_COMPLETE_KEY] = False


def save_input_values(state: MutableMapping, fields: Mapping[str, object]) -> None:
    """Keep a durable copy because Streamlit may discard hidden widget keys."""
    state[INPUT_VALUES_KEY] = {
        key: str(fields.get(key, "") or "")
        for key in INPUT_KEYS
    }


def restore_input_values(state: MutableMapping) -> None:
    """Restore unmounted input widget values before their widgets are created."""
    saved = state.get(INPUT_VALUES_KEY, {})
    for key in INPUT_KEYS:
        if key not in state and key in saved:
            state[key] = saved[key]


def start_new_analysis(state: MutableMapping) -> None:
    """Clear all result and input state, leaving navigation intact."""
    invalidate_analysis(state)
    state.pop(INPUT_VALUES_KEY, None)
    for key in INPUT_KEYS:
        state.pop(key, None)


def save_analysis(
    state: MutableMapping,
    fields: Mapping[str, object],
    result: dict,
) -> None:
    """Store a prediction together with the exact input that produced it."""
    state[ANALYSIS_RESULT_KEY] = result
    state[LAST_INPUT_KEY] = input_signature(fields)
    save_input_values(state, fields)
    state[ANALYSIS_COMPLETE_KEY] = True


def get_current_analysis(
    state: MutableMapping,
    fields: Mapping[str, object],
) -> dict | None:
    """Return a result only when it still belongs to the visible field values."""
    result = state.get(ANALYSIS_RESULT_KEY)
    if not state.get(ANALYSIS_COMPLETE_KEY) or result is None:
        return None
    if state.get(LAST_INPUT_KEY) != input_signature(fields):
        invalidate_analysis(state)
        return None
    return result
