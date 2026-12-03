"""Prediction helpers that preserve the saved JobShield ML pipeline."""

import re
from collections.abc import Mapping

import numpy as np
from bs4 import BeautifulSoup

from src.risk_analysis import detect_signals


MODEL_TEXT_FIELDS = (
    "job_title",
    "company_profile",
    "job_description",
    "candidate_requirements",
    "salary_details",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "job_function",
)

TRAINING_MISSING_TEXT = {
    "company_profile",
    "candidate_requirements",
    "salary_details",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "job_function",
}


def clean_text(text: str) -> str:
    """Use the same HTML stripping and normalization as the original app."""
    text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    return text.lower().strip()


def combine_job_fields(fields: Mapping[str, object]) -> str:
    """Join the trained fields in source order with training-time null tokens."""
    return " ".join(
        (str(fields.get(key, "") or "").strip() or "Not Specified")
        if key in TRAINING_MISSING_TEXT else
        str(fields.get(key, "") or "").strip()
        for key in MODEL_TEXT_FIELDS
        if key in TRAINING_MISSING_TEXT or str(fields.get(key, "") or "").strip()
    )


def _class_index(classes, desired: int) -> int:
    for index, value in enumerate(classes):
        try:
            if int(value) == desired:
                return index
        except (TypeError, ValueError):
            continue
    raise ValueError(f"The saved model does not contain class {desired}.")


def explain_linear_model(vector, model, vectorizer, fraud_index: int) -> dict:
    """Return additive Logistic Regression feature contributions when available.

    These are model-score contributions in log-odds space, not causal reasons
    about whether the employer is fraudulent.
    """
    coefficients = getattr(model, "coef_", None)
    if coefficients is None or np.asarray(coefficients).ndim != 2 or coefficients.shape[0] != 1:
        return {"toward_fraud": [], "toward_legitimate": []}

    fraud_direction = np.asarray(coefficients[0], dtype=float)
    if fraud_index == 0:
        fraud_direction = -fraud_direction

    row = vector.tocsr()
    contributions = np.asarray(row.multiply(fraud_direction).toarray()).ravel()
    if contributions.size != len(vectorizer.get_feature_names_out()):
        return {"toward_fraud": [], "toward_legitimate": []}

    names = vectorizer.get_feature_names_out()
    nonzero = np.flatnonzero(contributions)
    fraud_order = sorted(nonzero, key=lambda index: contributions[index], reverse=True)
    legitimate_order = sorted(nonzero, key=lambda index: contributions[index])

    def pack(indices):
        return [
            {"term": str(names[index]), "contribution": float(contributions[index])}
            for index in indices[:5]
        ]

    return {
        "toward_fraud": pack([index for index in fraud_order if contributions[index] > 0]),
        "toward_legitimate": pack([index for index in legitimate_order if contributions[index] < 0]),
    }


def analyze_posting(
    fields: Mapping[str, object],
    model,
    vectorizer,
    threshold: float,
) -> dict:
    """Score a posting and return ML, rule, evidence, and completeness separately."""
    if not str(fields.get("job_description", "") or "").strip():
        raise ValueError("Enter a job description before analysis.")
    combined = combine_job_fields(fields)
    cleaned = clean_text(combined)
    if not cleaned:
        raise ValueError("Enter a job description with readable text before analysis.")

    vector = vectorizer.transform([cleaned])
    classes = list(model.classes_)
    fraud_index = _class_index(classes, 1)
    legitimate_index = _class_index(classes, 0)
    probabilities = np.asarray(model.predict_proba(vector)[0], dtype=float)
    fraud_probability = float(probabilities[fraud_index])
    legitimate_probability = float(probabilities[legitimate_index])
    model_explanation = explain_linear_model(vector, model, vectorizer, fraud_index)
    observations = detect_signals(fields)

    return {
        "prediction": int(fraud_probability >= float(threshold)),
        "fraud_probability": fraud_probability,
        "legitimate_probability": legitimate_probability,
        "threshold": float(threshold),
        "model_probability_calibrated": False,
        "model_explanation": model_explanation,
        **observations,
    }
