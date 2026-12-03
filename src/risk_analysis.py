"""Transparent rule checks and information-completeness observations.

These rules are separate from the machine-learning score. They do not determine
the model prediction or produce a combined numeric risk score.
"""

import re
from collections.abc import Mapping

from bs4 import BeautifulSoup


RULES = (
    {
        "name": "Recruitment or processing fee",
        "category": "Payment request",
        "severity": "high",
        "reason": "The text names a recruitment-related fee or charge. Verify the request independently before paying anything.",
        "pattern": re.compile(r"\b(?:registration|application|recruitment|processing)\s+(?:fee|fees|charge|charges)\b", re.I),
    },
    {
        "name": "Security deposit request",
        "category": "Payment request",
        "severity": "high",
        "reason": "The text requests a security or refundable deposit connected with the job.",
        "pattern": re.compile(r"\b(?:security\s+deposit|refundable\s+deposit|deposit\s+(?:before|prior\s+to)\s+(?:joining|starting|employment))\b", re.I),
    },
    {
        "name": "Payment before employment",
        "category": "Payment request",
        "severity": "high",
        "reason": "The text links a payment to starting work or securing the position.",
        "pattern": re.compile(r"\b(?:pay|payment|send|transfer)\b.{0,60}\b(?:before\s+(?:starting|joining|employment)|to\s+secure\s+(?:the\s+)?(?:job|position)|to\s+begin\s+work)\b", re.I),
    },
    {
        "name": "Specific high-frequency earnings claim",
        "category": "Compensation claim",
        "severity": "medium",
        "reason": "A specific daily or weekly earnings promise appears in the text. JobShield does not verify whether the amount is realistic for this role or location.",
        "pattern": re.compile(r"\b(?:earn|make|income\s+of)\s+(?:[$£€]\s*)?\d[\d,.]*(?:\s*(?:k|thousand))?\s*(?:per\s+(?:day|week)|daily|weekly)\b", re.I),
    },
    {
        "name": "Guaranteed income claim",
        "category": "Compensation claim",
        "severity": "medium",
        "reason": "The text presents income as guaranteed. Confirm the compensation terms in a formal offer.",
        "pattern": re.compile(r"\b(?:guaranteed\s+(?:income|salary|earnings)|earnings?\s+guaranteed)\b", re.I),
    },
    {
        "name": "Guaranteed employment or placement claim",
        "category": "Hiring claim",
        "severity": "medium",
        "reason": "The text promises a guaranteed job, employment, or placement.",
        "pattern": re.compile(r"\bguaranteed\s+(?:job|employment|placement|position)\b", re.I),
    },
    {
        "name": "Urgent application pressure",
        "category": "Urgency claim",
        "severity": "medium",
        "reason": "The text uses immediate or time-limited language to press for a quick response.",
        "pattern": re.compile(r"\b(?:apply\s+immediately|urgent(?:ly)?\s+hiring|limited\s+(?:slots|positions)\s+available|respond\s+within\s+\d+\s+hours|act\s+now)\b", re.I),
    },
    {
        "name": "Hiring without an interview",
        "category": "Hiring process",
        "severity": "medium",
        "reason": "The text says the hiring process does not require an interview. Confirm the process with the employer through an independently verified channel.",
        "pattern": re.compile(r"\b(?:without\s+an\s+interview|no\s+interview\s+required|hired\s+immediately)\b", re.I),
    },
    {
        "name": "Sensitive financial information request",
        "category": "Sensitive information",
        "severity": "high",
        "reason": "The text refers to bank credentials, one-time codes, or account details. Do not share passwords or one-time codes with recruiters.",
        "pattern": re.compile(r"\b(?:bank\s+(?:details|information|account|password|credentials)|routing\s+number|account\s+number|one[- ]time\s+(?:password|code)|\bOTP\b|bank\s+PIN)\b", re.I),
    },
    {
        "name": "Messaging-app-only contact",
        "category": "Contact channel",
        "severity": "medium",
        "reason": "The text appears to restrict contact or applications to a messaging app. Verify the recruiter through a separate official channel.",
        "pattern": re.compile(r"\b(?:contact|message|apply|interview|communicate)\b.{0,50}\b(?:only\s+(?:on|via|through)|exclusively\s+(?:on|via|through))\s+(?:whats?app|telegram|signal)\b|\b(?:whats?app|telegram|signal)\b.{0,35}\b(?:only|exclusively)\b", re.I),
    },
)

FIELD_LABELS = {
    "job_title": "Job title",
    "company_profile": "Company name/profile",
    "job_description": "Job description",
    "candidate_requirements": "Candidate requirements",
    "salary_details": "Salary/benefits",
    "contact_details": "Contact/application details",
    "employment_type": "Employment type",
    "required_experience": "Required experience",
    "required_education": "Required education",
    "industry": "Industry",
    "job_function": "Job function",
}

FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "aol.com", "icloud.com",
}
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
URL_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s<>\]\[()]+|(?<![@\w])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}(?:/[^\s<>\]\[()]*)?",
    re.I,
)
REMOTE_ONLY_PATTERN = re.compile(r"\b(?:fully\s+remote|remote[- ]only|100%\s+remote|work\s+from\s+anywhere)\b", re.I)
ONSITE_ONLY_PATTERN = re.compile(r"\b(?:on[- ]site\s+only|onsite\s+only|in[- ]office\s+only|must\s+work\s+(?:from|at)\s+(?:the\s+)?office)\b", re.I)


def _visible_text(value: object) -> str:
    return BeautifulSoup(str(value or ""), "html.parser").get_text(" ").strip()


def _evidence_excerpt(text: str, start: int, end: int, radius: int = 48) -> str:
    """Return a short excerpt containing the exact matched source text."""
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    excerpt = text[left:right].strip()
    if left:
        excerpt = "…" + excerpt
    if right < len(text):
        excerpt += "…"
    return excerpt


def detect_signals(fields: Mapping[str, object]) -> dict:
    """Inspect only supplied content and keep missing data separate from signals."""
    visible = {key: _visible_text(fields.get(key, "")) for key in FIELD_LABELS}
    signals = []
    seen = set()

    for rule in RULES:
        for key, text in visible.items():
            match = rule["pattern"].search(text)
            if not match:
                continue
            identity = (rule["name"], key)
            if identity in seen:
                continue
            seen.add(identity)
            signals.append({
                "name": rule["name"],
                "category": rule["category"],
                "severity": rule["severity"],
                "source": FIELD_LABELS[key],
                "evidence": _evidence_excerpt(text, match.start(), match.end()),
                "reason": rule["reason"],
            })

    description = visible["job_description"]
    remote_match = REMOTE_ONLY_PATTERN.search(description)
    onsite_match = ONSITE_ONLY_PATTERN.search(description)
    if remote_match and onsite_match:
        signals.append({
            "name": "Contradictory work-location instructions",
            "category": "Posting consistency",
            "severity": "medium",
            "source": FIELD_LABELS["job_description"],
            "evidence": f"“{remote_match.group(0)}” conflicts with “{onsite_match.group(0)}”",
            "reason": "The description contains both remote-only and on-site-only instructions. Ask the employer to clarify the actual work arrangement.",
        })

    word_count = len(re.findall(r"\b\w+\b", description))
    information_gaps = []
    for key in ("job_title", "company_profile", "candidate_requirements", "salary_details", "contact_details"):
        if not visible[key]:
            information_gaps.append(f"{FIELD_LABELS[key]} not provided")
    if description and word_count < 25:
        information_gaps.append("Job description is very short; role context may be incomplete")

    website_matches = URL_PATTERN.findall(visible["company_profile"])
    website_provided = website_matches[0].rstrip(".,;") if website_matches else None

    communication_signals = []
    for key in ("company_profile", "contact_details"):
        for email in EMAIL_PATTERN.findall(visible[key]):
            domain = email.rsplit("@", 1)[1].lower()
            if domain in FREE_EMAIL_DOMAINS:
                communication_signals.append({
                    "name": "Personal email provider supplied",
                    "category": "Contact channel",
                    "severity": "medium",
                    "source": FIELD_LABELS[key],
                    "evidence": email,
                    "reason": "This address uses a general email provider. That does not establish whether the employer is legitimate; verify it independently.",
                })
    signals.extend(communication_signals)

    present = [FIELD_LABELS[key] for key, value in visible.items() if value]
    return {
        "signals": signals,
        "information_gaps": information_gaps,
        "information_provided": present,
        "company_website": website_provided,
        "company_verification": "Not independently verified; JobShield does not perform live company verification.",
    }
