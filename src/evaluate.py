import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

def evaluate_model(model, X_test, y_test, class_names=None):
    """
    Evaluates a trained classifier model on test data.
    Returns a dictionary of key evaluation metrics.
    """
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    
    # Calculate Macro and Weighted Precision, Recall, F1
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='macro', zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted', zero_division=0
    )
    
    cm = confusion_matrix(y_test, y_pred, labels=class_names)
    report = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)
    
    metrics = {
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "predictions": y_pred.tolist()
    }
    
    return metrics

def plot_confusion_matrix(cm, class_names, output_path=None, title="Confusion Matrix"):
    """
    Plots and saves a styled Confusion Matrix heatmap using Seaborn/Matplotlib.
    """
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        square=True
    )
    plt.title(title, fontsize=14, pad=12, fontweight='bold')
    plt.xlabel('Predicted Category', fontsize=11, labelpad=8)
    plt.ylabel('Actual Category', fontsize=11, labelpad=8)
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved successfully to: {output_path}")
    
    plt.close()

if __name__ == "__main__":
    print("Evaluation module loaded successfully.")
