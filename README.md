# 📬 Auto Email / Support Ticket Categorizer

An end-to-end NLP-based machine learning pipeline that automatically classifies incoming customer support emails and tickets into appropriate departments, detects ticket urgency, calculates confidence scores, and routes low-confidence predictions to human review.

---

## 📌 Problem Statement

Customer support teams frequently receive hundreds of emails and tickets daily containing diverse inquiries regarding billing, technical errors, HR requests, and general questions. Manually reading, tagging, and routing each ticket is slow, inefficient, and error-prone. 

This project provides an automated, explainable, and lightweight machine learning solution to accurately categorize support tickets in real-time, prioritize critical/urgent emergencies, and route low-confidence predictions for human verification.

---

## 🎯 Objective

- Build a fast, lightweight, and explainable NLP text classification system using Python and `scikit-learn`.
- Automatically categorize support tickets into **four departments**:
  1. **Billing** (Invoices, payment errors, refunds, subscriptions)
  2. **Technical** (Bugs, system down, server timeouts, errors)
  3. **HR** (Leaves, payroll, benefits, policy inquiries)
  4. **General** (General questions, office hours, press, feedback)
- Integrate a **rule-based priority tagger** (`Urgent` vs `Normal`).
- Implement a **confidence-based human review threshold** (default 60%).
- Provide an interactive web dashboard using **Streamlit**.

---

## ✨ Features

- **Text Preprocessing**: Handles missing values, combines subject and body text, converts to lowercase, normalizes whitespace, and strips special noise.
- **TF-IDF Feature Extraction**: Converts raw ticket text into numerical features using unigrams and bigrams (`ngram_range=(1,2)`).
- **Model Comparison**: Benchmarks **Multinomial Naive Bayes** against **Logistic Regression** on a stratified train/test split.
- **Model Serialization**: Saves the trained scikit-learn pipeline (`TF-IDF Vectorizer` + `Classifier`) using `Joblib` for consistent inference.
- **Priority Tagging**: Rule-based keyword matching for urgent/critical support terms (*urgent, emergency, down, critical, immediately, broken*).
- **Human Review Routing**: Flags predictions with top confidence score $< 60\%$ as `"Needs Human Review"`.
- **Streamlit Web Application**: Interactive GUI for single ticket submission, confidence meter gauges, priority badges, category distribution charts, and batch ticket testing.
- **Jupyter Notebook**: Complete step-by-step notebook for assessment review.

---

## 🛠️ Tech Stack

- **Language**: Python 3.14 / 3.x
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning & NLP**: Scikit-Learn (TF-IDF Vectorizer, Multinomial Naive Bayes, Logistic Regression)
- **Model Serialization**: Joblib
- **Visualization**: Matplotlib, Seaborn
- **Web Interface**: Streamlit

*(Note: Lightweight NLP design with zero dependency on deep learning or transformer frameworks like PyTorch or TensorFlow).*

---

## 📊 Dataset Description

The project uses a realistic synthetic dataset stored in `data/tickets.csv` containing **140 labeled support emails** evenly balanced across all four departments:

| Column | Description | Example |
| :--- | :--- | :--- |
| `subject` | Ticket subject line | *"Urgent: Payment failed on invoice #94021"* |
| `body` | Main email message body | *"My credit card was charged twice today. Please issue refund..."* |
| `category` | Department target label | `Billing` / `Technical` / `HR` / `General` |

*Class Distribution*:
- **Billing**: 35 tickets (25.0%)
- **Technical**: 35 tickets (25.0%)
- **HR**: 35 tickets (25.0%)
- **General**: 35 tickets (25.0%)

---

## 🔬 Methodology & Pipeline Architecture

```
Raw Support Ticket (Subject + Body)
               │
               ▼
   [Text Preprocessing] ── (Combine subject & body, lowercase, clean noise)
               │
               ▼
    [Stratified Train/Test Split] ── (80% Train / 20% Test, random_state=42)
               │
               ▼
     [TF-IDF Vectorization] ── (Unigrams & Bigrams, min_df=2, sublinear_tf)
               │
               ▼
     [Model Comparison] ── (Multinomial Naive Bayes vs Logistic Regression)
               │
               ▼
     [Model Evaluation] ── (Accuracy, Macro F1, Weighted F1, Confusion Matrix)
               │
               ▼
     [Pipeline Serialization] ── (Joblib model export -> models/ticket_categorizer.pkl)
               │
               ▼
      [Inference Engine] ── (Priority Detection + Confidence Score Thresholding)
               │
   ┌───────────┴───────────┐
   ▼                       ▼
Confidence >= 60%       Confidence < 60%
[Routed to Department]  [Needs Human Review]
```

---

## 📈 Evaluation Metrics & Results

Model performance was evaluated on a 20% stratified test set (28 tickets):

| Model Candidate | Accuracy | Macro F1-Score | Weighted F1-Score | Macro Precision | Macro Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Selected)* | **96.43%** | **96.49%** | **96.43%** | **96.88%** | **96.43%** |
| **Multinomial Naive Bayes** | 92.86% | 93.18% | 92.86% | 94.44% | 92.86% |

**Selected Model**: **Logistic Regression** achieved superior overall classification performance and balanced F1-score across all 4 departments.

---

## 💡 Example Predictions

Below are results from evaluating 5 unseen test tickets:

```text
[Ticket #1]
  Subject         : Urgent: Payment failed and double charge on invoice #88102
  Predicted Category: Billing
  Confidence Score: 92.4%
  Priority Tag    : Urgent
  Routing Decision: Billing Department

[Ticket #2]
  Subject         : Production Database Connection Timeout Error
  Predicted Category: Technical
  Confidence Score: 95.8%
  Priority Tag    : Urgent
  Routing Decision: Technical Department

[Ticket #3]
  Subject         : Request for Paid Leave Balance & Maternity Leave Guidelines
  Predicted Category: HR
  Confidence Score: 94.1%
  Priority Tag    : Normal
  Routing Decision: HR Department

[Ticket #4]
  Subject         : Inquiry on Office Opening Hours for Holiday
  Predicted Category: General
  Confidence Score: 88.7%
  Priority Tag    : Normal
  Routing Decision: General Department

[Ticket #5]
  Subject         : Vague feedback regarding dashboard interface
  Predicted Category: General
  Confidence Score: 48.3%
  Priority Tag    : Normal
  Routing Decision: Needs Human Review (Confidence below 60% threshold)
```

---

## 📂 Project Structure

```
Automatic Email Tracker/
├── data/
│   ├── generate_dataset.py       # Script to generate synthetic support dataset
│   └── tickets.csv               # Dataset CSV (140 balanced support tickets)
├── notebooks/
│   ├── build_notebook.py         # Helper script to build Jupyter notebook
│   └── ticket_categorizer.ipynb  # Comprehensive Jupyter Notebook walkthrough
├── src/
│   ├── __init__.py               # Package initializer
│   ├── preprocessing.py          # Text cleaning and subject/body combination
│   ├── train.py                  # Training pipeline, model comparison & serialization
│   ├── evaluate.py               # Metric calculations & confusion matrix plotting
│   └── predict.py                # Inference, priority tagger & human review router
├── models/
│   ├── ticket_categorizer.pkl    # Serialized Joblib Scikit-Learn Pipeline
│   ├── metadata.json             # Model metrics, hyperparams & versioning
│   └── confusion_matrix.png      # Confusion matrix heatmap visualization
├── app.py                        # Interactive Streamlit Web Application
├── requirements.txt              # Core project dependencies
├── README.md                     # Professional documentation
└── .gitignore                    # Version control exclusion rules
```

---

## ⚡ Installation & Setup

### 1. Prerequisites
Ensure Python 3.9+ is installed on your system.

### 2. Clone / Open Directory
Navigating to project root:
```bash
cd "Automatic Email Tracker"
```

### 3. Create & Activate Virtual Environment
On Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### 1. Generate Dataset (Optional)
```bash
python -m data.generate_dataset
```

### 2. Train the Model Pipeline
Run the modular training script:
```bash
python -m src.train
```
This outputs class distributions, benchmarks Naive Bayes vs. Logistic Regression, saves the best model to `models/ticket_categorizer.pkl`, exports `models/metadata.json`, and generates `models/confusion_matrix.png`.

### 3. Run Inference CLI Test
Test predictions on 5 sample unseen tickets:
```bash
python -m src.predict
```

### 4. Launch Streamlit Web Application
Start the interactive UI:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 📝 Reflection Note (Bonus Objective)

> **What would you improve with more data or time?**
> 1. **Active Learning Feedback Loop**: Implement an interactive human-in-the-loop workflow where support agents correct low-confidence predictions directly in Streamlit, automatically appending validated tickets to a retrain queue.
> 2. **Fine-Grained Sub-Category Tagging**: Expand beyond primary department routing to multi-label hierarchical classification (e.g., `Billing -> Duplicate Charge`, `Technical -> Database Error`).
> 3. **Contextual Keyword Boosting & Sentiment Escalation**: Blend TF-IDF feature weights with rule-based customer sentiment scores (e.g., detecting high frustration) to dynamically boost escalation priority for high-value SLA accounts.

