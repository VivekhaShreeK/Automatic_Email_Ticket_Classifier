import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import preprocess_dataframe, clean_text, combine_subject_body
from src.evaluate import evaluate_model, plot_confusion_matrix

def train_and_evaluate_models(data_path="data/tickets.csv", model_dir="models"):
    """
    Main training pipeline:
    1. Loads or generates dataset
    2. Preprocesses text
    3. Stratified train/test split (80/20)
    4. Extracts TF-IDF features
    5. Trains and compares Multinomial Naive Bayes & Logistic Regression
    6. Selects & saves the best performing model pipeline using Joblib
    """
    print("=" * 60)
    print("AUTO EMAIL / SUPPORT TICKET CATEGORIZER - TRAINING PIPELINE")
    print("=" * 60)

    # 1. Dataset Loading
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Generating synthetic dataset...")
        from data.generate_dataset import generate_synthetic_dataset
        generate_synthetic_dataset()

    print(f"\n[Step 1/6] Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Total samples loaded: {len(df)}")
    
    print("\nClass Distribution:")
    class_dist = df['category'].value_counts()
    for cat, count in class_dist.items():
        print(f" - {cat:<12}: {count} samples ({count/len(df)*100:.1f}%)")

    # 2. Preprocessing
    print("\n[Step 2/6] Running text preprocessing pipeline...")
    df_clean = preprocess_dataframe(df)
    
    X = df_clean['cleaned_text']
    y = df_clean['category']
    categories = sorted(y.unique().tolist())

    # 3. Train/Test Split
    print("\n[Step 3/6] Splitting data into Stratified Train (80%) and Test (20%) sets (random_state=42)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training set size: {len(X_train)} samples")
    print(f"Testing set size : {len(X_test)} samples")

    # 4. Feature Extraction & Model Comparison
    print("\n[Step 4/6] Defining TF-IDF Vectorizer parameters:")
    print(" - ngram_range = (1, 2)")
    print(" - min_df      = 2")
    print(" - sublinear_tf= True")

    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000)
    }

    results = {}
    fitted_pipelines = {}

    print("\n[Step 5/6] Training & Evaluating Candidate Models:")
    print("-" * 60)

    for name, clf in models.items():
        # Build end-to-end Pipeline so vectorizer and model are bundled
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ('classifier', clf)
        ])
        
        # Fit on training data
        pipeline.fit(X_train, y_train)
        
        # Evaluate on test set
        metrics = evaluate_model(pipeline, X_test, y_test, class_names=categories)
        
        results[name] = metrics
        fitted_pipelines[name] = pipeline

        print(f"\n>>> Model: {name}")
        print(f"  Accuracy          : {metrics['accuracy']*100:.2f}%")
        print(f"  Macro F1-Score    : {metrics['macro_f1']*100:.2f}%")
        print(f"  Weighted F1-Score : {metrics['weighted_f1']*100:.2f}%")
        print(f"  Macro Precision   : {metrics['macro_precision']*100:.2f}%")
        print(f"  Macro Recall      : {metrics['macro_recall']*100:.2f}%")

    # 5. Model Selection
    # Select best model based on Macro F1 Score
    best_model_name = max(results, key=lambda k: results[k]['macro_f1'])
    best_pipeline = fitted_pipelines[best_model_name]
    best_metrics = results[best_model_name]

    print("\n" + "=" * 60)
    print(f"BEST MODEL SELECTED: {best_model_name}")
    print(f"Macro F1-Score     : {best_metrics['macro_f1']*100:.2f}%")
    print(f"Accuracy           : {best_metrics['accuracy']*100:.2f}%")
    print("=" * 60)

    print("\nClassification Report for Best Model:")
    print(best_metrics['classification_report'])

    # 6. Model Serialization & Metadata Saving
    print("\n[Step 6/6] Saving trained model pipeline and evaluation artifacts...")
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, "ticket_categorizer.pkl")
    joblib.dump(best_pipeline, model_path)
    print(f"Saved joblib model pipeline to : {model_path}")

    # Plot Confusion Matrix
    cm_path = os.path.join(model_dir, "confusion_matrix.png")
    plot_confusion_matrix(
        cm=np.array(best_metrics['confusion_matrix']),
        class_names=categories,
        output_path=cm_path,
        title=f"Confusion Matrix - {best_model_name}"
    )

    # Save Metadata
    metadata = {
        "model_name": best_model_name,
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_size": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "categories": categories,
        "metrics": {
            "accuracy": round(best_metrics['accuracy'], 4),
            "macro_precision": round(best_metrics['macro_precision'], 4),
            "macro_recall": round(best_metrics['macro_recall'], 4),
            "macro_f1": round(best_metrics['macro_f1'], 4),
            "weighted_f1": round(best_metrics['weighted_f1'], 4)
        },
        "all_model_performances": {
            k: {
                "accuracy": round(v['accuracy'], 4),
                "macro_f1": round(v['macro_f1'], 4)
            } for k, v in results.items()
        },
        "vectorizer_config": {
            "ngram_range": [1, 2],
            "min_df": 2,
            "sublinear_tf": True
        }
    }

    metadata_path = os.path.join(model_dir, "metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved model metadata to       : {metadata_path}")

    print("\nTraining completed successfully!")
    return best_pipeline, metadata

if __name__ == "__main__":
    train_and_evaluate_models()
