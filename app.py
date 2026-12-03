"""JobShield Streamlit application and model-backed risk analysis UI."""

import html
from pathlib import Path

import joblib
import streamlit as st
from src.analysis_state import (
    INPUT_KEYS,
    get_current_analysis,
    initialize_analysis_state,
    invalidate_analysis,
    restore_input_values,
    save_analysis,
    save_input_values,
    start_new_analysis,
)
from src.prediction import analyze_posting


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
PAGES = ["Home", "Analyze Job", "Risk Intelligence", "How It Works", "About"]
NAV_ICONS = {
    "Home": "⌂",
    "Analyze Job": "⌕",
    "Risk Intelligence": "◈",
    "How It Works": "◎",
    "About": "ⓘ",
}


@st.cache_resource
def load_model_assets():
    """Load the existing classifier, vectorizer, and saved threshold once."""
    model = joblib.load(MODEL_DIR / "jobshield_model.pkl")
    tfidf = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
    threshold = float(joblib.load(MODEL_DIR / "threshold.pkl"))
    return model, tfidf, threshold


model, tfidf, threshold = load_model_assets()


st.set_page_config(
    page_title="JobShield | Job Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#080d18;--surface:#0f1929;--surface2:#121f32;--line:#24344b;--text:#eff5ff;--muted:#99a9bf;--blue:#63a4ff;--cyan:#63dce9;--green:#64dfb0}
.stApp{background:radial-gradient(ellipse at 75% 2%,rgba(27,93,163,.16),transparent 37%),var(--bg);color:var(--text);font-family:'DM Sans',sans-serif}
[data-testid="stHeader"]{background:transparent;height:2.2rem}
[data-testid="stToolbar"]{right:1rem}
[data-testid="stSidebar"]{background:#0a111e;border-right:1px solid rgba(58,79,108,.45)}
[data-testid="stSidebar"]>div:first-child{padding-top:1rem}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#a9b7cc}
.block-container{max-width:1320px;padding-top:1.25rem;padding-bottom:2.5rem}
h1,h2,h3{font-family:'Manrope',sans-serif!important;letter-spacing:-.7px;color:#f4f7ff}
.brand{display:flex;align-items:center;gap:11px;padding:8px 4px 21px;border-bottom:1px solid var(--line);margin:0 0 18px}
.brand-mark{height:40px;width:40px;display:grid;place-items:center;border:1px solid #335985;border-radius:13px;background:linear-gradient(145deg,#18395e,#101b2d);font-size:20px;box-shadow:0 0 22px rgba(75,153,255,.13)}
.brand-name{font:800 18px Manrope,sans-serif;letter-spacing:-.5px;color:#f3f7ff}
.brand-tag{font-size:9px;color:#8497b1;letter-spacing:1.55px;text-transform:uppercase;margin-top:2px}
.nav-label,.eyebrow{font-size:10px;font-weight:700;letter-spacing:1.65px;text-transform:uppercase;color:#72baff}
.nav-label{padding:7px 9px 10px;color:#72839c}
[data-testid="stSidebar"] div.stButton>button{width:100%;justify-content:flex-start;text-align:left;background:transparent;border:1px solid transparent;color:#9cabc0;min-height:40px;padding:0 12px;border-radius:9px;font-size:13px;font-weight:600;transition:background .18s,border-color .18s,color .18s}
[data-testid="stSidebar"] div.stButton>button:hover{background:#111f32;border-color:#263a55;color:#eff6ff}
[data-testid="stSidebar"] div.stButton>button[kind="primary"]{background:#142943;border-color:#294c75;color:#eaf4ff}
.sidebar-status{margin-top:25px;padding:12px;border:1px solid #24463f;border-radius:11px;background:#10221f;color:#91e4c1;font-size:11px;font-weight:700}
.status-dot{display:inline-block;width:7px;height:7px;margin:0 8px 1px 1px;border-radius:50%;background:#55dda7;box-shadow:0 0 10px #55dda7}
.sidebar-foot{border-top:1px solid var(--line);margin-top:22px;padding:15px 5px;color:#75859b;font-size:10px;line-height:1.7}
.topline{display:flex;justify-content:space-between;align-items:center;margin:2px 0 19px;color:#8092ac;font-size:11px}
.top-status{border:1px solid #24463f;background:#10221f;border-radius:99px;padding:7px 11px;color:#93e6c3;font-size:10px;font-weight:700;white-space:nowrap}
.hero{position:relative;overflow:hidden;display:grid;grid-template-columns:1.04fr .96fr;align-items:center;gap:30px;min-height:330px;border:1px solid #263c57;border-radius:22px;padding:40px 46px;background:radial-gradient(ellipse at 78% 47%,rgba(46,126,196,.2),transparent 35%),linear-gradient(120deg,#101c2e,#0d1726 70%);box-shadow:0 20px 65px rgba(0,0,0,.19)}
.hero:after{content:'';position:absolute;inset:0;pointer-events:none;background:linear-gradient(115deg,transparent 52%,rgba(88,165,239,.035) 75%,transparent)}
.hero-copy,.hero-art{position:relative;z-index:1}
.hero h1{font-size:clamp(36px,4.1vw,55px);line-height:1.08;margin:12px 0 15px;max-width:590px}
.hero-copy p{font-size:15px;line-height:1.75;color:#a7b6ca;max-width:550px;margin:0}
.trust-line{display:flex;align-items:center;gap:9px;margin-top:19px;color:#9db0c8;font-size:11px}
.trust-icon{color:#76e0ba;border:1px solid #315b52;background:#10251f;border-radius:7px;padding:4px 6px}
.hero-art{min-height:235px;display:grid;place-items:center}
.orbit{position:relative;width:min(100%,365px);height:270px;display:grid;place-items:center}
.orbit-ring{position:absolute;border:1px solid rgba(93,162,226,.2);border-radius:50%;width:245px;height:245px;box-shadow:0 0 70px rgba(58,128,195,.08),inset 0 0 35px rgba(65,129,191,.05)}
.orbit-ring.inner{width:178px;height:178px;border-style:dashed;border-color:rgba(93,162,226,.24);animation:spin 38s linear infinite}
.shield-core{width:122px;height:140px;display:grid;place-items:center;clip-path:polygon(50% 0,92% 16%,87% 63%,72% 83%,50% 100%,28% 83%,13% 63%,8% 16%);background:linear-gradient(155deg,#245989,#142c49 60%,#102239);filter:drop-shadow(0 0 28px rgba(65,154,244,.25));border:0}
.shield-core svg{width:56px;height:64px;filter:drop-shadow(0 0 10px rgba(98,217,234,.45))}
.orbit-chip{position:absolute;padding:8px 10px;border:1px solid #2b4561;border-radius:9px;background:rgba(12,24,40,.94);color:#b9c9dd;font-size:10px;box-shadow:0 8px 24px rgba(0,0,0,.2)}
.chip-one{top:37px;left:5px}.chip-two{right:0;top:75px}.chip-three{bottom:30px;left:25px}
@keyframes spin{to{transform:rotate(360deg)}}
.section-head{margin:30px 0 14px}.section-head h2{font-size:25px;margin:5px 0 5px}.section-head p{color:var(--muted);font-size:13px;margin:0}
.feature-card{height:100%;min-height:150px;border:1px solid #24354c;border-radius:14px;padding:18px 19px;background:linear-gradient(145deg,#111d2e,#0e1725);transition:transform .18s,border-color .18s,background .18s}
.feature-card:hover{transform:translateY(-3px);border-color:#3a6389;background:linear-gradient(145deg,#14243a,#0e1725)}
.feature-icon{height:35px;width:35px;display:grid;place-items:center;border:1px solid #294767;border-radius:10px;background:#132943;color:#75c9ff;font-size:17px}
.feature-card h3{font-size:14px;margin:12px 0 6px}.feature-card p{color:#93a3b8;font-size:12px;line-height:1.6;margin:0}
.workflow{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.workflow-item{position:relative;min-height:111px;border:1px solid #23344a;border-radius:12px;padding:14px;background:#0e1827}
.workflow-num{color:#6fb8ff;font:800 11px Manrope,sans-serif;letter-spacing:1px}.workflow-item h3{font-size:12px;margin:10px 0 4px}.workflow-item p{color:#8798af;font-size:10px;line-height:1.5;margin:0}
.final-cta{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-top:26px;padding:22px 26px;border:1px solid #294766;border-radius:15px;background:radial-gradient(ellipse at 80% 50%,rgba(46,126,196,.16),transparent 42%),#101c2c}
.final-cta h2{font-size:19px;margin:0 0 4px}.final-cta p{font-size:12px;color:#9eafc4;margin:0}
div.stButton>button,div[data-testid="stFormSubmitButton"] button{border-radius:9px;min-height:43px;font-weight:700;font-size:12px;transition:transform .16s,filter .16s}
div.stButton>button:hover,div[data-testid="stFormSubmitButton"] button:hover{transform:translateY(-1px);filter:brightness(1.1)}
div[data-testid="stTextInput"] input,div[data-testid="stTextArea"] textarea{background:#0b1421;border:1px solid #2a3a50;border-radius:9px;color:#eef4ff;font-size:13px}
div[data-testid="stTextInput"] input:focus,div[data-testid="stTextArea"] textarea:focus{border-color:#548eca;box-shadow:0 0 0 1px #548eca}
div[data-testid="stTextInput"] label,div[data-testid="stTextArea"] label{color:#d5deeb;font-size:12px;font-weight:600}
.workspace{max-width:900px;margin:0 auto}.workspace-intro{margin:12px 0 17px}.workspace-intro h1{font-size:29px;margin:7px 0}.workspace-intro p{font-size:13px;color:#9eacc0;margin:0}
div[data-testid="stForm"]{border:1px solid #24354c;border-radius:15px;padding:22px;background:linear-gradient(145deg,#111d2d,#0e1725)}
.content-panel{border:1px solid #24354c;border-radius:15px;padding:22px;background:linear-gradient(145deg,#111d2d,#0e1725)}
.form-caption{color:#93a4ba;font-size:12px;margin:-3px 0 14px}
.result{height:100%;min-height:150px;border:1px solid #2b435b;border-radius:14px;padding:22px;background:#101b2a}
.result.good{border-color:#28644f;background:linear-gradient(120deg,#10251f,#101a29 70%)}.result.bad{border-color:#713947;background:linear-gradient(120deg,#2a1720,#101a29 70%)}
.result h2{font-size:21px;margin:9px 0}.result p{font-size:12px;line-height:1.65;color:#aab7ca;margin:0}.result-icon{font-size:19px}
.risk-box{border:1px solid #263950;border-radius:14px;padding:17px;background:#101b2a}.risk-label{font-size:10px;letter-spacing:1px;color:#91a2ba}.risk-number{font:800 30px Manrope,sans-serif;margin:5px 0 3px}.risk-track{height:9px;border-radius:99px;background:#26364c;overflow:hidden;margin:12px 0 5px}.risk-fill{height:100%;border-radius:99px}
.signal{border:1px solid #523541;border-radius:9px;background:#211923;color:#f0c4cb;font-size:12px;padding:11px 13px;margin:7px 0}.tip{border:1px solid #26374e;border-radius:9px;background:#111d2b;color:#c3d0e3;font-size:12px;line-height:1.5;padding:11px 13px;margin:7px 0}
.info-card{height:100%;border:1px solid #25374e;border-radius:13px;padding:17px;background:#101a29}.info-card h3{font-size:14px;margin:9px 0 6px}.info-card p{font-size:12px;color:#9aabc0;line-height:1.6;margin:0}
.detail-row{display:flex;gap:13px;padding:13px 0;border-bottom:1px solid #23334a}.detail-num{color:#72baff;font:800 12px Manrope,sans-serif;min-width:25px}.detail-row h3{font-size:13px;margin:0 0 4px}.detail-row p{color:#98a9bf;font-size:12px;line-height:1.55;margin:0}
.muted-note{font-size:11px!important;color:#8496ad!important;line-height:1.6!important}
.evidence-card{border:1px solid #4a3740;background:#171923;border-radius:10px;padding:12px 14px;margin:8px 0;color:#cbd5e3;font-size:12px;line-height:1.55}
.evidence-quote{color:#f2d5dc;font-style:italic;margin:7px 0}
.signal-meta{color:#95a5bb;font-size:10px;letter-spacing:.45px;text-transform:uppercase}
.gap-card{border:1px solid #3f3b2e;background:#1e1b15;border-radius:9px;padding:10px 12px;margin:6px 0;color:#ddca9e;font-size:12px}
.cue-card{border:1px solid #293b51;background:#101d2d;border-radius:9px;padding:9px 12px;margin:6px 0;color:#c0ccdc;font-size:12px}
@media(max-width:850px){.hero{grid-template-columns:1fr;padding:29px;gap:4px}.hero-art{min-height:185px}.orbit{height:195px}.orbit-ring{width:185px;height:185px}.orbit-ring.inner{width:140px;height:140px}.shield-core{transform:scale(.82)}.workflow{grid-template-columns:repeat(2,1fr)}.workflow-item:last-child{grid-column:span 2}}
@media(max-width:600px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:23px 20px;min-height:0}.hero h1{font-size:36px}.hero-copy p{font-size:13px}.hero-art{min-height:150px}.orbit{height:160px}.orbit-ring{width:150px;height:150px}.orbit-ring.inner{width:112px;height:112px}.chip-one{left:0}.chip-three{left:3px}.workflow{grid-template-columns:1fr}.workflow-item:last-child{grid-column:auto}.final-cta{align-items:flex-start;flex-direction:column;padding:19px}div[data-testid="stForm"],.content-panel{padding:16px}}
</style>
""", unsafe_allow_html=True)


def go_to(page):
    st.session_state.navigation = page
    st.rerun()


def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-mark">🛡</div><div><div class="brand-name">JobShield</div><div class="brand-tag">Risk intelligence</div></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-label">Workspace</div>', unsafe_allow_html=True)
        active_page = st.session_state.get("navigation", "Home")
        for page in PAGES:
            kind = "primary" if active_page == page else "secondary"
            if st.button(f"{NAV_ICONS[page]}    {page}", key=f"nav_{page}", type=kind, use_container_width=True):
                go_to(page)
        st.markdown('<div class="sidebar-status"><span class="status-dot"></span>AI engine ready</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-foot">JOBSHIELD · VERSION 1.0<br>Machine learning assisted job screening</div>', unsafe_allow_html=True)
    return active_page


def render_topline():
    st.markdown('<div class="topline"><span>JOBSHIELD <span style="color:#52657f">/</span> TRUST & SAFETY</span><span class="top-status"><span class="status-dot"></span>MODEL READY</span></div>', unsafe_allow_html=True)


def render_home():
    st.markdown('''<section class="hero"><div class="hero-copy"><div class="eyebrow">A clearer signal in a noisy job market</div><h1>Stay Ahead of<br>Job Scams.</h1><p>Intelligent job fraud detection powered by Machine Learning. Analyze suspicious job postings, uncover warning signals, and make safer career decisions.</p><div class="trust-line"><span class="trust-icon">✓</span> Screening powered by your trained model and saved threshold</div></div><div class="hero-art"><div class="orbit"><div class="orbit-ring"></div><div class="orbit-ring inner"></div><div class="shield-core"><svg viewBox="0 0 64 72" fill="none" aria-hidden="true"><path d="M32 4 55 13v19c0 16-9 27-23 36C18 59 9 48 9 32V13L32 4Z" stroke="#8de2ef" stroke-width="2.5"/><path d="m22 35 7 7 14-16" stroke="#a9eeec" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg></div><div class="orbit-chip chip-one">◈ &nbsp;Risk signals</div><div class="orbit-chip chip-two">✳ &nbsp;ML analysis</div><div class="orbit-chip chip-three">✓ &nbsp;Safer decisions</div></div></div></section>''', unsafe_allow_html=True)
    cta1, cta2, _ = st.columns([1.35, 1.7, 3.95])
    with cta1:
        if st.button("Analyze a Job  →", type="primary", key="home_analyze"):
            go_to("Analyze Job")
    with cta2:
        if st.button("Explore How It Works  ↗", key="home_how"):
            go_to("How It Works")

    st.markdown('<div class="section-head"><div class="eyebrow">Designed for confident decisions</div><h2>Smarter Job Search. Safer Decisions.</h2><p>Practical screening that brings model output and useful safety guidance together.</p></div>', unsafe_allow_html=True)
    feature_cols = st.columns(3, gap="medium")
    features = [
        ("✳", "AI-Powered Detection", "The trained classifier analyzes the text you provide and returns its actual prediction score."),
        ("◈", "Risk Intelligence", "See the model score alongside the saved decision threshold used to classify the posting."),
        ("✓", "Safety Insights", "Review matching warning phrases and practical steps for verifying an opportunity."),
    ]
    for col, (icon, title, copy) in zip(feature_cols, features):
        with col:
            st.markdown(f'<div class="feature-card"><div class="feature-icon">{icon}</div><h3>{title}</h3><p>{copy}</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-head"><div class="eyebrow">A transparent workflow</div><h2>How JobShield Works</h2></div>', unsafe_allow_html=True)
    render_workflow(compact=True)

    st.markdown('<div class="final-cta"><div><h2>Your Next Opportunity Should Be Safe.</h2><p>Pause, check the signals, and verify suspicious job postings before you share information.</p></div></div>', unsafe_allow_html=True)
    final1, _ = st.columns([1.5, 7])
    with final1:
        if st.button("Analyze a Job Now  →", type="primary", key="home_final_analyze", use_container_width=True):
            go_to("Analyze Job")


def render_workflow(compact=False):
    steps = [
        ("01", "Submit job details", "Provide the description and available role information."),
        ("02", "Text preprocessing", "Remove markup, normalize spacing, and clean the text."),
        ("03", "TF-IDF features", "Transform the posting with the saved vectorizer."),
        ("04", "ML classification", "The trained classifier estimates the fraud score."),
        ("05", "Risk assessment", "Compare the score with the saved threshold and review signals."),
    ]
    st.markdown('<div class="workflow">' + "".join(f'<div class="workflow-item"><div class="workflow-num">{number}</div><h3>{title}</h3><p>{copy}</p></div>' for number, title, copy in steps) + '</div>', unsafe_allow_html=True)


def current_input_values():
    saved = st.session_state.get("analysis_input_values", {})
    return {key: st.session_state.get(key, saved.get(key, "")) for key in INPUT_KEYS}


def invalidate_current_analysis():
    save_input_values(st.session_state, current_input_values())
    invalidate_analysis(st.session_state)


def clear_for_new_analysis():
    start_new_analysis(st.session_state)
    st.session_state.navigation = "Analyze Job"


def render_analysis(result):
    is_fraud = int(result["prediction"]) == 1
    fraud_score = float(result["fraud_probability"])
    legitimate_score = float(result["legitimate_probability"])
    decision = "Potentially Fraudulent" if is_fraud else "Likely Legitimate"
    explanation = (
        "The saved model score meets or exceeds the configured threshold. Review the evidence and verify the employer."
        if is_fraud else
        "The saved model score is below its configured threshold. This is not a guarantee that the opportunity is safe."
    )
    status_class = "bad" if is_fraud else "good"
    status_icon = "⚠" if is_fraud else "✓"
    status_color = "#ef626d" if is_fraud else "#58d6a2"

    st.markdown("#### Model assessment")
    left, right = st.columns([1.2, .8], gap="medium")
    with left:
        st.markdown(f'<div class="result {status_class}"><div class="result-icon">{status_icon}</div><h2>{html.escape(decision)}</h2><p>{html.escape(explanation)}</p><p class="muted-note">Threshold-based model classification: {result["threshold"]:.3f}</p></div>', unsafe_allow_html=True)
    with right:
        st.markdown(f'<div class="risk-box"><div class="risk-label">MODEL FRAUD SCORE · UNCALIBRATED</div><div class="risk-number">{fraud_score * 100:.2f}%</div><div class="risk-track"><div class="risk-fill" style="width:{max(0,min(1,fraud_score))*100:.2f}%;background:{status_color}"></div></div><div class="risk-label">Legitimate class score: {legitimate_score * 100:.2f}%</div><div class="risk-label">Fraud class score: {fraud_score * 100:.2f}%</div></div>', unsafe_allow_html=True)

    st.markdown("##### Rule-based warning evidence")
    if result["signals"]:
        for signal in result["signals"]:
            st.markdown(
                f'<div class="evidence-card"><div class="signal-meta">{html.escape(signal["severity"].title())} · {html.escape(signal["category"])} · From {html.escape(signal["source"])}</div><strong>{html.escape(signal["name"])}</strong><div class="evidence-quote">“{html.escape(signal["evidence"])}”</div><span>{html.escape(signal["reason"])}</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<div class="tip">No rule-based warning patterns matched the supplied text. That does not establish that the job is legitimate.</div>', unsafe_allow_html=True)

    st.markdown("##### Information completeness")
    if result["information_provided"]:
        supplied = ", ".join(html.escape(item) for item in result["information_provided"])
        st.markdown(f'<div class="cue-card"><strong>Information supplied:</strong> {supplied}. This describes field completeness only; it is not a positive safety or verification signal.</div>', unsafe_allow_html=True)
    if result["information_gaps"]:
        for gap in result["information_gaps"]:
            st.markdown(f'<div class="gap-card">Not provided / limited: {html.escape(gap)}. Missing information is not treated as proof of fraud.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="cue-card">The key company and role fields in this form were supplied. Completeness does not verify the employer.</div>', unsafe_allow_html=True)

    website = result["company_website"]
    if website:
        website_line = f"Website supplied: {html.escape(website)}. It has not been independently verified."
    else:
        website_line = "No company website was supplied. JobShield does not perform live company verification."
    st.markdown(f'<div class="cue-card">Company verification: {website_line}</div>', unsafe_allow_html=True)

    explanation = result["model_explanation"]
    if explanation["toward_fraud"] or explanation["toward_legitimate"]:
        st.markdown("##### Text features contributing to the model score")
        st.caption("These are additive Logistic Regression feature contributions in log-odds space, not causal proof about the employer.")
        cue_cols = st.columns(2, gap="small")
        with cue_cols[0]:
            st.markdown("**Contributed toward fraud class**")
            for item in explanation["toward_fraud"]:
                st.markdown(f'<div class="cue-card">{html.escape(item["term"])} · +{item["contribution"]:.3f}</div>', unsafe_allow_html=True)
            if not explanation["toward_fraud"]:
                st.markdown('<div class="muted-note">No non-zero feature contribution available.</div>', unsafe_allow_html=True)
        with cue_cols[1]:
            st.markdown("**Contributed toward legitimate class**")
            for item in explanation["toward_legitimate"]:
                st.markdown(f'<div class="cue-card">{html.escape(item["term"])} · {item["contribution"]:.3f}</div>', unsafe_allow_html=True)
            if not explanation["toward_legitimate"]:
                st.markdown('<div class="muted-note">No non-zero feature contribution available.</div>', unsafe_allow_html=True)

    st.markdown("##### Safety recommendations")
    recommendations = [
        "Verify the employer and vacancy through its official website and independently published contact details.",
        "Never pay money to secure a job or share bank passwords, one-time codes, or account credentials.",
        "Confirm the recruiter's identity through a separate channel before sending sensitive documents.",
    ]
    if any("Payment request" == item["category"] for item in result["signals"]):
        recommendations.insert(0, "Pause and independently verify any requested fee, deposit, or payment before proceeding.")
    st.markdown("\n".join(f"- {tip}" for tip in recommendations))
    st.markdown('<p class="muted-note">The model score is not calibrated to real-world fraud probability. Rule indicators are transparent text checks. JobShield does not combine the model score and rule signals into an additional numeric risk score, independently verify employers, or make subjective judgments about writing professionalism.</p>', unsafe_allow_html=True)


def render_analyze_page():
    restore_input_values(st.session_state)
    st.markdown('<div class="workspace-intro"><div class="eyebrow">Screen a job posting</div><h1>Analyze a Job</h1><p>Changing any field clears the prior result immediately. Missing optional details are shown separately, not treated as fraud evidence.</p></div>', unsafe_allow_html=True)
    st.markdown("#### Core posting details")
    st.text_input("Job Title", placeholder="e.g. Senior Product Designer", key="job_title", on_change=invalidate_current_analysis)
    st.text_input("Company Name & Profile", placeholder="Company name, background, or official website", key="company_profile", on_change=invalidate_current_analysis)
    st.text_area("Job Description *", placeholder="Paste the complete job description here...", height=155, key="job_description", on_change=invalidate_current_analysis)
    st.text_area("Candidate Requirements", placeholder="Skills, qualifications, and experience required...", height=95, key="candidate_requirements", on_change=invalidate_current_analysis)

    with st.expander("Salary, contact, and additional role details", expanded=False):
        st.text_area("Salary, Benefits or Perks", placeholder="Compensation and benefits as stated in the posting", height=75, key="salary_details", on_change=invalidate_current_analysis)
        st.text_area("Contact / Application Details", placeholder="Recruiter email, phone, application link, or stated contact channel", height=75, key="contact_details", on_change=invalidate_current_analysis)
        left, right = st.columns(2, gap="medium")
        with left:
            st.text_input("Employment Type", placeholder="Full-time, contract, remote...", key="employment_type", on_change=invalidate_current_analysis)
            st.text_input("Required Experience", placeholder="e.g. 3+ years", key="required_experience", on_change=invalidate_current_analysis)
            st.text_input("Required Education", placeholder="Degree or equivalent experience", key="required_education", on_change=invalidate_current_analysis)
        with right:
            st.text_input("Industry", placeholder="e.g. Financial services", key="industry", on_change=invalidate_current_analysis)
            st.text_input("Job Function", placeholder="Engineering, sales, operations...", key="job_function", on_change=invalidate_current_analysis)

    analyze_clicked = st.button("Analyze Job Posting  →", type="primary", use_container_width=True, key="run_job_analysis")
    if analyze_clicked:
        fields = current_input_values()
        invalidate_analysis(st.session_state)
        if not str(fields["job_description"]).strip():
            st.warning("Add a job description before running the analysis.")
        else:
            try:
                with st.spinner("Analyzing the supplied posting…"):
                    result = analyze_posting(fields, model, tfidf, threshold)
                save_analysis(st.session_state, fields, result)
                st.rerun()
            except Exception as exc:
                st.error(f"The analysis could not be completed: {exc}")

    current = get_current_analysis(st.session_state, current_input_values())
    if current is not None:
        render_analysis(current)
        st.markdown('<div class="result-actions"></div>', unsafe_allow_html=True)
        st.button("＋  New Analysis", on_click=clear_for_new_analysis, key="new_analysis", use_container_width=True)


def render_risk_page():
    st.markdown('<div class="workspace-intro"><div class="eyebrow">Model score and safety signals</div><h1>Risk Intelligence</h1><p>Model output, text evidence, and information gaps are reported as separate findings.</p></div>', unsafe_allow_html=True)
    current = get_current_analysis(st.session_state, current_input_values())
    if current is not None:
        render_analysis(current)
        st.button("＋  New Analysis", on_click=clear_for_new_analysis, key="new_analysis_risk", use_container_width=True)
    else:
        a, b = st.columns([1, 1], gap="medium")
        with a:
            st.markdown(f'<div class="content-panel"><div class="eyebrow">Decision method</div><h3>Saved threshold: {threshold:.3f}</h3><p class="muted-note">The Logistic Regression output is an uncalibrated model score. Scores at or above the saved threshold are classified as potentially fraudulent.</p></div>', unsafe_allow_html=True)
        with b:
            st.markdown('<div class="content-panel"><div class="eyebrow">Current session</div><h3>No current analysis</h3><p class="muted-note">Analyze a posting to show its score, warning evidence, and missing-information notes here.</p></div>', unsafe_allow_html=True)
        st.markdown("#### Safety principles")
        st.markdown('<div class="tip">Verify employers using independently published contact channels.</div><div class="tip">Never pay money to secure a job or share passwords and one-time codes.</div><div class="tip">Missing details and text signals are observations, not proof of fraud.</div>', unsafe_allow_html=True)


def render_how_page():
    st.markdown('<div class="workspace-intro"><div class="eyebrow">The screening pipeline</div><h1>How It Works</h1><p>From a raw posting to a model score, each step follows the existing JobShield workflow.</p></div>', unsafe_allow_html=True)
    render_workflow()
    st.markdown("#### Behind the score")
    detail = [
        ("01", "Dataset preparation", "The project training workflow prepares labeled job posting records for supervised classification."),
        ("02", "Data cleaning", "Text fields are combined, HTML markup is removed, whitespace is normalized, and characters are cleaned."),
        ("03", "TF-IDF vectorization", "The saved TF-IDF vectorizer maps words and phrases in a posting into numerical features."),
        ("04", "Logistic Regression", "The saved trained classifier produces the fraud-class score from the text features."),
        ("05", "Threshold decision", f"The score is compared against the existing threshold.pkl value ({threshold:.4f}) to determine the displayed classification."),
        ("06", "Risk presentation", "The app presents the actual model score, prediction, phrase matches, and general safety guidance."),
    ]
    for number, title, copy in detail:
        st.markdown(f'<div class="detail-row"><div class="detail-num">{number}</div><div><h3>{title}</h3><p>{copy}</p></div></div>', unsafe_allow_html=True)
    st.markdown('<p class="muted-note">Warning indicators are simple phrase checks. The model score is uncalibrated and should be treated as a screening signal.</p>', unsafe_allow_html=True)


def render_about_page():
    st.markdown('<div class="workspace-intro"><div class="eyebrow">Project overview</div><h1>About JobShield</h1><p>An applied machine learning project focused on safer online job search decisions.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="content-panel"><div class="eyebrow">The problem</div><h3>Job seekers need a clearer way to review suspicious listings.</h3><p class="muted-note">Fraudulent job postings can use misleading promises to solicit money or sensitive personal information. A listing can be difficult to assess from its wording alone.</p><div style="height:12px"></div><div class="eyebrow">The solution</div><h3>Model assisted text screening with practical safety guidance.</h3><p class="muted-note">JobShield applies a trained text classifier to the provided posting, compares its score with a saved threshold, and surfaces matching warning phrases from a small checklist.</p></div>', unsafe_allow_html=True)
    st.markdown("#### Project methodology")
    cols = st.columns(3, gap="small")
    cards = [
        ("Objective", "Demonstrate a machine learning workflow that helps users screen job posting text and consider safer next steps."),
        ("Machine learning", "TF-IDF feature extraction with a trained Logistic Regression classifier and a persisted decision threshold."),
        ("Technologies", "Python, Streamlit, scikit-learn, TF-IDF, Logistic Regression, Joblib, and BeautifulSoup."),
    ]
    for col, (title, copy) in zip(cols, cards):
        with col:
            st.markdown(f'<div class="info-card"><div class="eyebrow">{title}</div><p>{copy}</p></div>', unsafe_allow_html=True)
    st.markdown('<p class="muted-note">JobShield is a project demonstration and screening aid. It does not verify employers or guarantee a job offer is safe.</p>', unsafe_allow_html=True)


initialize_analysis_state(st.session_state)
page = render_sidebar()
render_topline()

if page == "Home":
    render_home()
elif page == "Analyze Job":
    render_analyze_page()
elif page == "Risk Intelligence":
    render_risk_page()
elif page == "How It Works":
    render_how_page()
else:
    render_about_page()
