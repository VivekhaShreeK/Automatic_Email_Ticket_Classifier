import os
import json
import pandas as pd
import streamlit as st
from src.predict import predict_ticket, load_model_pipeline

st.set_page_config(
    page_title="Auto Email / Ticket Categorizer",
    page_icon="📬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Theme in Session State
if "theme" not in st.session_state:
    st.session_state["theme"] = "light"

def on_toggle_change():
    if st.session_state.theme_toggle_widget:
        st.session_state["theme"] = "dark"
    else:
        st.session_state["theme"] = "light"

# Dynamic Custom Styling for Light / Dark Mode
current_theme = st.session_state.get("theme", "light")

if current_theme == "dark":
    theme_css = """
    <style>
        .stApp {
            background-color: #0F172A !important;
            color: #F8FAFC !important;
        }
        [data-testid="stSidebar"] {
            background-color: #1E293B !important;
            border-right: 1px solid #334155 !important;
        }
        [data-testid="stSidebar"] *, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] div, [data-testid="stSidebar"] label {
            color: #E2E8F0 !important;
        }
        [data-testid="stHeader"] {
            background-color: transparent !important;
        }
        .main-title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #F8FAFC !important;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            font-size: 1.05rem;
            color: #94A3B8 !important;
            margin-bottom: 1.5rem;
        }
        .card {
            background-color: #1E293B !important;
            border-radius: 10px;
            padding: 1.2rem;
            border: 1px solid #334155 !important;
            margin-bottom: 1rem;
            color: #F8FAFC !important;
        }
        .stMarkdown, .stMarkdown p, .stMarkdown span, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, label {
            color: #F8FAFC !important;
        }
        .stCaption, caption {
            color: #94A3B8 !important;
        }
        input[type="text"], textarea, div[data-baseweb="input"], div[data-baseweb="textarea"] {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border-color: #475569 !important;
        }
        div[data-baseweb="input"] > input, textarea {
            color: #F8FAFC !important;
            background-color: #1E293B !important;
        }
        .stButton > button {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border: 1px solid #475569 !important;
        }
        .stButton > button:hover {
            background-color: #334155 !important;
            border-color: #64748B !important;
            color: #FFFFFF !important;
        }
        button[kind="primaryFormSubmit"] {
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            border: none !important;
        }
        button[kind="primaryFormSubmit"]:hover {
            background-color: #1D4ED8 !important;
        }
        [data-testid="stMetricValue"] {
            color: #38BDF8 !important;
        }
        [data-testid="stMetricLabel"] {
            color: #94A3B8 !important;
        }
        .metric-badge {
            display: inline-block;
            padding: 0.35rem 0.8rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.9rem;
        }
        .badge-urgent {
            background-color: #450A0A !important;
            color: #FECACA !important;
            border: 1px solid #991B1B !important;
        }
        .badge-normal {
            background-color: #052E16 !important;
            color: #BBF7D0 !important;
            border: 1px solid #166534 !important;
        }
        .badge-billing { background-color: #0C4A6E !important; color: #BAE6FD !important; }
        .badge-tech { background-color: #581C87 !important; color: #F5D0FE !important; }
        .badge-hr { background-color: #713F12 !important; color: #FEF08A !important; }
        .badge-general { background-color: #334155 !important; color: #E2E8F0 !important; }
        button[data-baseweb="tab"] {
            color: #94A3B8 !important;
        }
        button[aria-selected="true"] {
            color: #38BDF8 !important;
            border-bottom-color: #38BDF8 !important;
        }
        [data-testid="stDataFrame"], div[data-testid="stTable"] {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
        }
        .stAlert {
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
        }
    </style>
    """
else:
    theme_css = """
    <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #F1F5F9;
            border-right: 1px solid #E2E8F0;
        }
        .main-title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1E293B;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            font-size: 1.05rem;
            color: #64748B;
            margin-bottom: 1.5rem;
        }
        .card {
            background-color: #FFFFFF;
            border-radius: 10px;
            padding: 1.2rem;
            border: 1px solid #E2E8F0;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        .metric-badge {
            display: inline-block;
            padding: 0.35rem 0.8rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.9rem;
        }
        .badge-urgent {
            background-color: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FCA5A5;
        }
        .badge-normal {
            background-color: #DCFCE7;
            color: #166534;
            border: 1px solid #86EFAC;
        }
        .badge-billing { background-color: #E0F2FE; color: #0369A1; }
        .badge-tech { background-color: #F3E8FF; color: #6B21A8; }
        .badge-hr { background-color: #FEF3C7; color: #92400E; }
        .badge-general { background-color: #F1F5F9; color: #334155; }
    </style>
    """

st.markdown(theme_css, unsafe_allow_html=True)

@st.cache_data
def get_model_metadata():
    meta_path = "models/metadata.json"
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            return json.load(f)
    return None

def main():
    # Header with Title and Mode Toggle in Top-Right
    col_title, col_toggle = st.columns([3.5, 1.2])

    with col_title:
        st.markdown('<div class="main-title">📬 Auto Email & Support Ticket Categorizer</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-title">Automated NLP Department Classification, Priority Detection & Human Review Routing</div>', unsafe_allow_html=True)

    with col_toggle:
        st.write("")
        st.toggle(
            "🌙 Dark Mode" if st.session_state["theme"] == "dark" else "☀️ Light Mode",
            value=(st.session_state["theme"] == "dark"),
            key="theme_toggle_widget",
            on_change=on_toggle_change
        )

    metadata = get_model_metadata()

    # Sidebar Controls & Information
    with st.sidebar:
        st.header("⚙️ Settings & Configuration")
        
        confidence_threshold = st.slider(
            "Human Review Confidence Threshold",
            min_value=0.40,
            max_value=0.90,
            value=0.60,
            step=0.05,
            help="If model confidence is below this threshold, the ticket is flagged for 'Needs Human Review'."
        )
        
        st.divider()
        st.header("📊 Model Metrics")
        
        if metadata:
            st.metric("Model Architecture", metadata.get("model_name", "N/A"))
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric("Accuracy", f"{metadata['metrics']['accuracy']*100:.1f}%")
            with col_m2:
                st.metric("Macro F1", f"{metadata['metrics']['macro_f1']*100:.1f}%")
            
            st.caption(f"📅 Trained: {metadata.get('training_date', 'N/A')}")
            st.caption(f"📁 Dataset: {metadata.get('dataset_size', 'N/A')} samples")
        else:
            st.warning("No trained model metadata found. Please run training pipeline.")

        st.divider()
        st.markdown("### 🏢 Department Categories")
        st.markdown("- 💳 **Billing**: Payments, Invoices, Refunds")
        st.markdown("- 💻 **Technical**: Bugs, System Down, Errors")
        st.markdown("- 👥 **HR**: Leave, Payroll, Benefits, Hiring")
        st.markdown("- ❓ **General**: General Inquiries, PR, Hours")

    # Main UI Tabs
    tab_single, tab_batch, tab_about = st.tabs(["🚀 Ticket Classifier", "📋 Batch Evaluation", "ℹ️ Methodology"])

    with tab_single:
        st.subheader("Submit Ticket for Classification")

        # Preset Sample Ticket Buttons
        st.caption("⚡ Quick Test Examples (Click to load):")
        col_ex1, col_ex2, col_ex3, col_ex4, col_ex5 = st.columns(5)

        sample_subject = ""
        sample_body = ""

        if col_ex1.button("💳 Billing Ticket"):
            sample_subject = "Urgent: Charged twice on invoice #99201"
            sample_body = "My credit card was debited twice for $149 today. Please refund duplicate charge immediately!"

        if col_ex2.button("💻 Tech Ticket"):
            sample_subject = "Database Connection Timeout 500 Error"
            sample_body = "Production system is down and returning HTTP 500 internal server error on login page."

        if col_ex3.button("👥 HR Ticket"):
            sample_subject = "Inquiry regarding PTO leave balance"
            sample_body = "Where can I find my updated casual paid leave balance for Q3 in the employee portal?"

        if col_ex4.button("❓ General Ticket"):
            sample_subject = "Office opening hours during holiday season"
            sample_body = "Could you please confirm the customer desk operating hours during the Thanksgiving weekend?"

        if col_ex5.button("⚠️ Low Confidence"):
            sample_subject = "Small comment about color"
            sample_body = "The text looks okay."

        # Input Form
        with st.form("ticket_form"):
            subject_input = st.text_input(
                "Ticket Subject Line:",
                value=sample_subject,
                placeholder="e.g. Cannot access my billing account..."
            )
            
            body_input = st.text_area(
                "Ticket Message Body:",
                value=sample_body,
                placeholder="e.g. I am trying to reset my password but the verification email link returns 404...",
                height=140
            )

            submit_btn = st.form_submit_button("🔍 Classify Ticket", use_container_width=True)

        if submit_btn or (sample_subject and sample_body):
            if not subject_input.strip() and not body_input.strip():
                st.error("Please enter a ticket subject or body message to classify.")
            else:
                with st.spinner("Analyzing ticket text and predicting department..."):
                    result = predict_ticket(
                        subject=subject_input,
                        body=body_input,
                        confidence_threshold=confidence_threshold
                    )

                st.divider()
                st.markdown("### 🎯 Classification Results")

                col_res1, col_res2, col_res3 = st.columns(3)

                with col_res1:
                    st.metric(
                        label="Predicted Category",
                        value=result["raw_predicted_category"]
                    )

                with col_res2:
                    st.metric(
                        label="Confidence Score",
                        value=result["confidence_pct"]
                    )

                with col_res3:
                    if result["priority"] == "Urgent":
                        st.markdown("<br><span class='metric-badge badge-urgent'>🚨 PRIORITY: URGENT</span>", unsafe_allow_html=True)
                    else:
                        st.markdown("<br><span class='metric-badge badge-normal'>🟢 PRIORITY: NORMAL</span>", unsafe_allow_html=True)

                st.write("")

                # Routing Banner
                if result["needs_human_review"]:
                    st.warning(
                        f"⚠️ **Routing Decision: {result['routing_decision']}**\n\n"
                        f"The highest prediction confidence ({result['confidence_pct']}) is below the required "
                        f"threshold ({confidence_threshold*100:.0f}%). Flagged for manual review."
                    )
                else:
                    st.success(
                        f"✅ **Routing Decision: {result['routing_decision']}**\n\n"
                        f"High confidence prediction ({result['confidence_pct']}). Automatically routed."
                    )

                # Class Probabilities Breakdown
                st.markdown("#### 📊 Category Probability Distribution")
                probs_df = pd.DataFrame([
                    {"Category": cat, "Probability (%)": prob * 100}
                    for cat, prob in result["class_probabilities"].items()
                ]).sort_values(by="Probability (%)", ascending=False)

                st.bar_chart(probs_df.set_index("Category"), height=220)

    with tab_batch:
        st.subheader("📋 Test Batch Predictions")
        st.write("Evaluate sample tickets from the synthetic dataset:")

        if os.path.exists("data/tickets.csv"):
            df_data = pd.read_csv("data/tickets.csv")
            sample_subset = df_data.sample(min(8, len(df_data)), random_state=42)

            results_list = []
            for _, row in sample_subset.iterrows():
                p = predict_ticket(row['subject'], row['body'], confidence_threshold=confidence_threshold)
                results_list.append({
                    "Subject": row['subject'][:45] + "...",
                    "Actual": row['category'],
                    "Predicted": p['raw_predicted_category'],
                    "Confidence": p['confidence_pct'],
                    "Priority": p['priority'],
                    "Routing": p['routing_decision']
                })
            
            st.dataframe(pd.DataFrame(results_list), use_container_width=True)
        else:
            st.warning("Dataset file `data/tickets.csv` not found.")

    with tab_about:
        st.subheader("ℹ️ Project & Methodology Summary")
        st.markdown("""
        ### Core NLP Architecture
        - **Preprocessing**: Handles missing values, combines subject and body, normalizes casing, and removes punctuation noise.
        - **Feature Extraction**: TF-IDF (Term Frequency-Inverse Document Frequency) using unigrams and bigrams (`ngram_range=(1,2)`).
        - **Classification Algorithm**: Multinomial Naive Bayes / Logistic Regression benchmarked on a stratified 80/20 train-test split.
        - **Priority Tagging**: Rule-based keyword matching for urgent/critical support terms.
        - **Confidence Thresholding**: Automated routing to department or 'Needs Human Review' fallback based on configurable threshold (default 60%).
        """)

if __name__ == "__main__":
    main()

