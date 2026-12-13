import math

import joblib
import pandas as pd
import streamlit as st

# ==========================================
# 1. PAGE CONFIGURATION (must come first)
# ==========================================

st.set_page_config(
    page_title="ChurnAI | Customer churn prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, scaler, feature_columns


try:
    model, scaler, feature_columns = load_artifacts()
except FileNotFoundError as err:
    st.error(
        f"Could not find a model file: {err.filename}. "
        "Put churn_model.pkl, scaler.pkl and feature_columns.pkl "
        "in the same folder as this app, then reload."
    )
    st.stop()


# ==========================================
# 3. STYLES
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700&family=Figtree:wght@400;500;600;700&display=swap');

:root {
    --ink: #16212B;
    --muted: #5B6773;
    --line: #DDE3EA;
    --paper: #F4F6F8;
    --card: #FFFFFF;
    --field: #F6F8FA;
    --teal: #0F766E;
    --teal-dark: #0B5C56;
}

/* Page */
.stApp {
    background: var(--paper);
    color: var(--ink);
    font-family: 'Figtree', system-ui, sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 4rem;
    padding-bottom: 5rem;
}

header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* Headings */
h1, h2, h3, .display {
    font-family: 'Bricolage Grotesque', 'Figtree', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -0.01em;
}

/* Page header */
.wordmark {
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: 'Bricolage Grotesque', sans-serif;
    font-weight: 700;
    font-size: 1.1rem;
    color: var(--ink);
    margin-bottom: 2rem;
}
.wordmark i {
    width: 12px; height: 12px;
    background: var(--teal);
    border-radius: 50%;
    display: inline-block;
}
.page-title {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 2.8rem;
    line-height: 1.1;
    font-weight: 700;
    margin: 0 0 1rem 0;
}
.page-sub {
    color: var(--muted);
    font-size: 1.1rem;
    line-height: 1.7;
    max-width: 560px;
    margin-bottom: 3rem;
}

/* Form */
div[data-testid="stForm"] {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 2.5rem 2.25rem;
}

.form-section {
    margin-top: 2.5rem;
    margin-bottom: 1.5rem;
}
.form-section:first-child { margin-top: 0; }
.form-section h3 {
    font-size: 1.25rem;
    font-weight: 600;
    margin: 0 0 0.35rem 0;
}
.form-section p {
    color: var(--muted);
    margin: 0;
    font-size: 0.95rem;
}

label, label p {
    color: #3C4852 !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
}

/* Inputs */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: var(--field) !important;
    border: 1px solid #D3DAE2 !important;
    border-radius: 8px !important;
    min-height: 46px;
}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within {
    border-color: var(--teal) !important;
    box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.18) !important;
}
input { color: var(--ink) !important; }

/* Submit button */
.stFormSubmitButton > button {
    background: var(--teal);
    color: #fff !important;
    border: none;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    font-weight: 600;
    font-size: 1rem;
    margin-top: 1.5rem;
}
.stFormSubmitButton > button:hover { background: var(--teal-dark); }
.stFormSubmitButton > button:focus-visible {
    outline: 3px solid rgba(15, 118, 110, 0.4);
    outline-offset: 2px;
}

/* Result panel stays in view while the form scrolls */
div[data-testid="stColumn"]:nth-of-type(2),
div[data-testid="column"]:nth-of-type(2) {
    position: sticky;
    top: 2rem;
    align-self: flex-start;
}

.result {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 2.5rem 2rem;
}
.gauge { display: block; margin: 0 auto 1.5rem auto; width: 100%; max-width: 280px; }
.gauge-fill { animation: gaugefill 0.9s ease-out; }
@keyframes gaugefill { from { stroke-dashoffset: 282.74; } }
@media (prefers-reduced-motion: reduce) { .gauge-fill { animation: none; } }

.verdict {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.7rem;
    font-weight: 700;
    text-align: center;
    margin-bottom: 0.75rem;
}
.pill-row { text-align: center; margin-bottom: 1.5rem; }
.pill {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    border-radius: 999px;
    font-size: 0.9rem;
    font-weight: 600;
}
.advice {
    color: var(--muted);
    line-height: 1.75;
    margin-bottom: 2rem;
    text-align: center;
}
.facts {
    border-top: 1px solid var(--line);
    padding-top: 1.5rem;
}
.facts div {
    display: flex;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.5rem 0;
    font-size: 0.95rem;
}
.facts span { color: var(--muted); }
.facts b { font-weight: 600; text-align: right; }

.empty-note {
    color: var(--muted);
    text-align: center;
    line-height: 1.75;
    margin: 0;
}

.note {
    color: var(--muted);
    font-size: 0.85rem;
    line-height: 1.6;
    margin-top: 1.25rem;
}
.footer {
    text-align: center;
    color: #7A8692;
    font-size: 0.9rem;
    margin-top: 5rem;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. HELPERS
# ==========================================

ARC = math.pi * 90  # length of the gauge arc

RISK = {
    "high": {
        "label": "High risk",
        "color": "#C23B3B",
        "tint": "#FBE9E9",
        "advice": "Consider reaching out soon, for example with a longer-term "
                  "contract offer or a review of their current plan.",
    },
    "medium": {
        "label": "Medium risk",
        "color": "#A86A0A",
        "tint": "#FBF1DD",
        "advice": "Worth a check-in. A short survey or a tailored offer "
                  "could help before they start to reconsider.",
    },
    "low": {
        "label": "Low risk",
        "color": "#2B7A4B",
        "tint": "#E4F3EA",
        "advice": "No action needed right now. Keep an eye on this customer "
                  "if their plan or billing changes.",
    },
}


def one_line(markup: str) -> str:
    """Collapse HTML to one line so Markdown never treats it as a code block."""
    return " ".join(line.strip() for line in markup.splitlines())


def gauge_svg(p=None, color="#C9D1D9"):
    """Half-circle gauge. p is a probability between 0 and 1, or None when empty."""
    ticks = ""
    for fraction in (0.40, 0.70):
        t = math.pi * (1 - fraction)
        x1, y1 = 110 + 78 * math.cos(t), 110 - 78 * math.sin(t)
        x2, y2 = 110 + 102 * math.cos(t), 110 - 102 * math.sin(t)
        ticks += (
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#9AA6B2" stroke-width="1.5"/>'
        )

    arc = "M 20 110 A 90 90 0 0 1 200 110"
    fill = ""
    text = "--"
    if p is not None:
        offset = ARC * (1 - p)
        fill = (
            f'<path class="gauge-fill" d="{arc}" fill="none" stroke="{color}" '
            f'stroke-width="16" stroke-linecap="round" '
            f'stroke-dasharray="{ARC:.2f}" stroke-dashoffset="{offset:.2f}"/>'
        )
        text = f"{p * 100:.1f}%"

    return one_line(f"""
    <svg class="gauge" viewBox="0 0 220 135" role="img"
         aria-label="Churn probability {text}">
        <path d="{arc}" fill="none" stroke="#E3E8EE" stroke-width="16"
              stroke-linecap="round"/>
        {fill}
        {ticks}
        <text x="110" y="104" text-anchor="middle" font-size="32" font-weight="700"
              fill="#16212B" font-family="Bricolage Grotesque, sans-serif">{text}</text>
        <text x="110" y="126" text-anchor="middle" font-size="12" fill="#5B6773"
              font-family="Figtree, sans-serif">chance of churn</text>
    </svg>
    """)


def section(title, note):
    st.markdown(
        one_line(f"""
        <div class="form-section">
            <h3>{title}</h3>
            <p>{note}</p>
        </div>
        """),
        unsafe_allow_html=True,
    )


# ==========================================
# 5. PAGE HEADER
# ==========================================

st.markdown(
    one_line("""
    <div class="wordmark"><i></i>ChurnAI</div>
    <div class="page-title">Will this customer stay?</div>
    <div class="page-sub">
        Enter a customer's plan and billing details. The model estimates how
        likely they are to leave, so you can act before they do.
    </div>
    """),
    unsafe_allow_html=True,
)


# ==========================================
# 6. LAYOUT: FORM (left) + RESULT (right)
# ==========================================

form_col, result_col = st.columns([1.55, 1], gap="large")

with form_col:
    with st.form("customer_form", border=False):

        section("About the customer", "Basic profile and how long they have been with you.")

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            partner = st.selectbox("Partner", ["Yes", "No"])
            tenure = st.number_input(
                "Tenure (months)", 0, 100, 12,
                help="How many months the customer has been subscribed.",
            )
        with c2:
            senior_citizen = st.selectbox(
                "Senior citizen", [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No",
            )
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        section("Phone and internet", "The main services on their plan.")

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            phone_service = st.selectbox("Phone service", ["Yes", "No"])
            internet_service = st.selectbox(
                "Internet service", ["DSL", "Fiber optic", "No"]
            )
        with c2:
            multiple_lines = st.selectbox(
                "Multiple lines", ["Yes", "No", "No phone service"]
            )

        section("Add-ons", "Extra services they pay for on top of the main plan.")

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            online_security = st.selectbox(
                "Online security", ["Yes", "No", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online backup", ["Yes", "No", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device protection", ["Yes", "No", "No internet service"]
            )
        with c2:
            tech_support = st.selectbox(
                "Tech support", ["Yes", "No", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming movies", ["Yes", "No", "No internet service"]
            )

        section("Contract and billing", "How the customer is billed and what they pay.")

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            payment_method = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
        with c2:
            monthly_charges = st.number_input(
                "Monthly charges", min_value=0.0, value=85.5, step=1.0
            )
            total_charges = st.number_input(
                "Total charges", min_value=0.0, value=1026.0, step=10.0
            )

        submitted = st.form_submit_button("Predict churn", use_container_width=True)


# ==========================================
# 7. PREDICTION ENGINE (unchanged logic)
# ==========================================

prediction = None
probability = None

if submitted:

    new_customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }])

    # One-hot encoding
    encoded_customer = pd.get_dummies(new_customer)

    # Match training columns
    encoded_customer = encoded_customer.reindex(
        columns=feature_columns,
        fill_value=0,
    )

    # Feature scaling
    scaled_customer = scaler.transform(encoded_customer)

    # Prediction
    prediction = model.predict(scaled_customer)

    # Churn probability
    yes_index = list(model.classes_).index("Yes")
    probability = model.predict_proba(scaled_customer)[0][yes_index]


# ==========================================
# 8. RESULT PANEL
# ==========================================

with result_col:

    if probability is None:
        st.markdown(
            one_line(f"""
            <div class="result">
                {gauge_svg()}
                <p class="empty-note">
                    Your result will appear here.<br>
                    Fill in the customer details, then select Predict churn.
                </p>
            </div>
            """),
            unsafe_allow_html=True,
        )

    else:
        if probability >= 0.70:
            level = RISK["high"]
        elif probability >= 0.40:
            level = RISK["medium"]
        else:
            level = RISK["low"]

        will_churn = prediction[0] == "Yes"
        verdict = "Likely to churn" if will_churn else "Likely to stay"
        verdict_color = RISK["high"]["color"] if will_churn else RISK["low"]["color"]

        facts = [
            ("Tenure", f"{tenure} months"),
            ("Contract", contract),
            ("Internet", internet_service),
            ("Monthly charges", f"{monthly_charges:,.2f}"),
            ("Payment", payment_method),
        ]
        facts_html = "".join(
            f"<div><span>{label}</span><b>{value}</b></div>" for label, value in facts
        )

        st.markdown(
            one_line(f"""
            <div class="result">
                {gauge_svg(float(probability), level["color"])}
                <div class="verdict" style="color:{verdict_color};">{verdict}</div>
                <div class="pill-row">
                    <span class="pill"
                          style="background:{level['tint']}; color:{level['color']};">
                        {level['label']}
                    </span>
                </div>
                <p class="advice">{level['advice']}</p>
                <div class="facts">{facts_html}</div>
            </div>
            """),
            unsafe_allow_html=True,
        )

        st.markdown(
            '<p class="note">Estimated by a trained Logistic Regression model. '
            'It is a guide, not a guarantee of customer behaviour. '
            'Risk bands: low under 40%, medium 40 to 70%, high above 70%.</p>',
            unsafe_allow_html=True,
        )


# ==========================================
# 9. FOOTER
# ==========================================

st.markdown(
    '<div class="footer">Built with Python, scikit-learn and Streamlit.</div>',
    unsafe_allow_html=True,
)
