import json
import os

def create_notebook():
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Auto Email / Support Ticket Categorizer\n",
                    "## Internship Assessment Project - NLP Machine Learning Pipeline\n",
                    "\n",
                    "This notebook demonstrates an end-to-end lightweight NLP pipeline for classifying support emails into four departments:\n",
                    "1. **Billing**\n",
                    "2. **Technical**\n",
                    "3. **HR**\n",
                    "4. **General**\n",
                    "\n",
                    "---"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 1: Import Libraries & Environment Setup"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import re\n",
                    "import json\n",
                    "import joblib\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "\n",
                    "from sklearn.model_selection import train_test_split\n",
                    "from sklearn.feature_extraction.text import TfidfVectorizer\n",
                    "from sklearn.naive_bayes import MultinomialNB\n",
                    "from sklearn.linear_model import LogisticRegression\n",
                    "from sklearn.pipeline import Pipeline\n",
                    "from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report\n",
                    "\n",
                    "print('Environment and libraries imported successfully!')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 2: Load Dataset & Data Understanding"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Generate dataset if missing\n",
                    "data_path = '../data/tickets.csv' if os.path.exists('../data/tickets.csv') else 'data/tickets.csv'\n",
                    "df = pd.read_csv(data_path)\n",
                    "print(f'Total tickets loaded: {len(df)}')\n",
                    "display(df.head())\n",
                    "\n",
                    "# Class distribution\n",
                    "plt.figure(figsize=(6, 4))\n",
                    "sns.countplot(data=df, x='category', palette='viridis')\n",
                    "plt.title('Department Class Distribution')\n",
                    "plt.xlabel('Category')\n",
                    "plt.ylabel('Count')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 3: Text Preprocessing Pipeline"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "def combine_subject_body(subject, body):\n",
                    "    s = str(subject) if pd.notna(subject) else ''\n",
                    "    b = str(body) if pd.notna(body) else ''\n",
                    "    return f'{s.strip()} {b.strip()}'.strip()\n",
                    "\n",
                    "def clean_text(text):\n",
                    "    text = str(text).lower()\n",
                    "    text = re.sub(r'[^a-z0-9\\s]', ' ', text)\n",
                    "    text = re.sub(r'\\s+', ' ', text).strip()\n",
                    "    return text\n",
                    "\n",
                    "# Combine subject and body and clean text\n",
                    "df['raw_combined'] = df.apply(lambda r: combine_subject_body(r['subject'], r['body']), axis=1)\n",
                    "df['cleaned_text'] = df['raw_combined'].apply(clean_text)\n",
                    "\n",
                    "print('Sample Preprocessed Text:')\n",
                    "print(df[['subject', 'cleaned_text', 'category']].head())"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 4: Stratified Train-Test Split"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "X = df['cleaned_text']\n",
                    "y = df['category']\n",
                    "\n",
                    "X_train, X_test, y_train, y_test = train_test_split(\n",
                    "    X, y, test_size=0.20, random_state=42, stratify=y\n",
                    ")\n",
                    "\n",
                    "print(f'Train shape: {X_train.shape}')\n",
                    "print(f'Test shape : {X_test.shape}')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 5: Feature Extraction & Model Comparison"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "models = {\n",
                    "    'Multinomial Naive Bayes': MultinomialNB(),\n",
                    "    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)\n",
                    "}\n",
                    "\n",
                    "results = {}\n",
                    "pipelines = {}\n",
                    "\n",
                    "categories = sorted(y.unique().tolist())\n",
                    "\n",
                    "for name, clf in models.items():\n",
                    "    pipe = Pipeline([\n",
                    "        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),\n",
                    "        ('classifier', clf)\n",
                    "    ])\n",
                    "    pipe.fit(X_train, y_train)\n",
                    "    y_pred = pipe.predict(X_test)\n",
                    "    \n",
                    "    acc = accuracy_score(y_test, y_pred)\n",
                    "    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)\n",
                    "    \n",
                    "    results[name] = {'Accuracy': acc, 'Macro F1': f1, 'Precision': p, 'Recall': r}\n",
                    "    pipelines[name] = pipe\n",
                    "    \n",
                    "    print(f'=== {name} ===')\n",
                    "    print(f'Accuracy: {acc*100:.2f}% | Macro F1: {f1*100:.2f}%')\n",
                    "    print(classification_report(y_test, y_pred, target_names=categories))\n"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 6: Select & Save Best Model Pipeline"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "best_name = max(results, key=lambda k: results[k]['Macro F1'])\n",
                    "best_pipe = pipelines[best_name]\n",
                    "print(f'Best Model Selected: {best_name}')\n",
                    "\n",
                    "# Save model\n",
                    "model_dir = '../models' if os.path.exists('../models') else 'models'\n",
                    "os.makedirs(model_dir, exist_ok=True)\n",
                    "joblib.dump(best_pipe, os.path.join(model_dir, 'ticket_categorizer.pkl'))\n",
                    "print('Model saved to ticket_categorizer.pkl successfully.')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Step 7: Prediction Function with Priority Tagging & Human Review Threshold"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "def predict_ticket_demo(subject, body, confidence_threshold=0.60):\n",
                    "    combined = combine_subject_body(subject, body)\n",
                    "    cleaned = clean_text(combined)\n",
                    "    \n",
                    "    # Priority detection\n",
                    "    priority_words = ['urgent', 'emergency', 'critical', 'down', 'immediately', 'failed']\n",
                    "    is_urgent = any(w in combined.lower() for w in priority_words)\n",
                    "    priority = 'Urgent' if is_urgent else 'Normal'\n",
                    "    \n",
                    "    # Model inference\n",
                    "    probs = best_pipe.predict_proba([cleaned])[0]\n",
                    "    classes = best_pipe.classes_\n",
                    "    max_idx = probs.argmax()\n",
                    "    cat = classes[max_idx]\n",
                    "    conf = probs[max_idx]\n",
                    "    \n",
                    "    routing = 'Needs Human Review' if conf < confidence_threshold else f'{cat} Department'\n",
                    "    \n",
                    "    return {\n",
                    "        'Subject': subject,\n",
                    "        'Predicted Category': cat,\n",
                    "        'Confidence Score': f'{conf*100:.1f}%',\n",
                    "        'Priority Tag': priority,\n",
                    "        'Routing Decision': routing\n",
                    "    }\n",
                    "\n",
                    "# Test on unseen tickets\n",
                    "samples = [\n",
                    "    ('Urgent: Invoice duplicate charge', 'I was charged twice $149 today. Please refund immediately!'),\n",
                    "    ('System down HTTP 500 error', 'Database connection pool exhausted in production.'),\n",
                    "    ('PTO leave balance inquiry', 'Where can I see my remaining holiday leave days?'),\n",
                    "    ('Office opening hours', 'What are your customer service hours?'),\n",
                    "    ('Unclear message', 'It looks okay.')\n",
                    "]\n",
                    "\n",
                    "for s, b in samples:\n",
                    "    res = predict_ticket_demo(s, b)\n",
                    "    print(res)\n",
                    "    print('-'*50)"
                ]
            }
        ],
        "metadata": {
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    os.makedirs("notebooks", exist_ok=True)
    nb_path = os.path.join("notebooks", "ticket_categorizer.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Jupyter Notebook successfully created at {nb_path}")

if __name__ == "__main__":
    create_notebook()
