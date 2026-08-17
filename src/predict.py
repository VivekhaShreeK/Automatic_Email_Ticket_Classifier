import os
import re
import joblib
import pandas as pd
from src.preprocessing import combine_subject_body, clean_text

PRIORITY_KEYWORDS = [
    r'\burgent\b', r'\bemergency\b', r'\bcritical\b', r'\bdown\b',
    r'\bnot working\b', r'\bimmediately\b', r'\basap\b', r'\bfailed\b',
    r'\bbroken\b', r'\bcrashes\b', r'\bfreeze\b', r'\blocked out\b'
]

_cached_pipeline = None

def load_model_pipeline(model_path="models/ticket_categorizer.pkl"):
    """
    Loads the trained Joblib pipeline from disk (caches in memory for fast inference).
    """
    global _cached_pipeline
    if _cached_pipeline is not None:
        return _cached_pipeline

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at '{model_path}'. "
            "Please run 'python -m src.train' first to train and save the model."
        )

    _cached_pipeline = joblib.load(model_path)
    return _cached_pipeline

def detect_priority(text: str) -> str:
    """
    Rule-based priority detector.
    Scans the raw combined text for emergency/high-severity keywords.
    Returns 'Urgent' if any priority keyword matches; otherwise 'Normal'.
    """
    if not text:
        return "Normal"
    
    text_lower = text.lower()
    for pattern in PRIORITY_KEYWORDS:
        if re.search(pattern, text_lower):
            return "Urgent"
    return "Normal"

def predict_ticket(subject: str, body: str, confidence_threshold: float = 0.60, model_path: str = "models/ticket_categorizer.pkl") -> dict:
    """
    Predicts department classification, confidence, priority, and routing decision for a support ticket.
    
    Parameters:
    - subject (str): Ticket subject line
    - body (str): Ticket body text
    - confidence_threshold (float): Threshold (default 0.60) below which ticket is flagged for Human Review.
    - model_path (str): Path to saved joblib model.
    
    Returns:
    - dict with keys:
      'subject', 'body', 'raw_predicted_category', 'confidence_score', 'confidence_pct',
      'priority', 'routing_decision', 'needs_human_review', 'class_probabilities'
    """
    # 1. Input preprocessing
    raw_combined = combine_subject_body(subject, body)
    cleaned_input = clean_text(raw_combined)

    if not cleaned_input:
        return {
            "subject": subject,
            "body": body,
            "raw_predicted_category": "General",
            "confidence_score": 0.0,
            "confidence_pct": "0.0%",
            "priority": "Normal",
            "routing_decision": "Needs Human Review",
            "needs_human_review": True,
            "class_probabilities": {},
            "error": "Input text is empty."
        }

    # 2. Priority Detection (Rule-based)
    priority = detect_priority(raw_combined)

    # 3. Model Inference
    pipeline = load_model_pipeline(model_path)
    
    # Get probability distribution across categories
    probabilities = pipeline.predict_proba([cleaned_input])[0]
    classes = pipeline.classes_

    # Find highest probability category
    max_idx = probabilities.argmax()
    predicted_category = classes[max_idx]
    confidence_score = float(probabilities[max_idx])
    
    class_probs = {cls: round(float(prob), 4) for cls, prob in zip(classes, probabilities)}

    # 4. Confidence-based Human Review Routing Logic
    needs_human_review = confidence_score < confidence_threshold
    if needs_human_review:
        routing_decision = "Needs Human Review"
    else:
        routing_decision = f"{predicted_category} Department"

    result = {
        "subject": subject,
        "body": body,
        "raw_predicted_category": predicted_category,
        "confidence_score": round(confidence_score, 4),
        "confidence_pct": f"{confidence_score * 100:.1f}%",
        "priority": priority,
        "routing_decision": routing_decision,
        "needs_human_review": needs_human_review,
        "confidence_threshold_used": confidence_threshold,
        "class_probabilities": class_probs
    }

    return result

def run_unseen_ticket_tests():
    """
    Test harness evaluating 5 manually created unseen support tickets.
    """
    test_tickets = [
        {
            "id": 1,
            "subject": "Urgent: Payment failed and double charge on invoice #88102",
            "body": "I was charged twice $99 on my credit card today for invoice #88102. Please issue an immediate refund and fix my billing issue immediately!"
        },
        {
            "id": 2,
            "subject": "Production Database Connection Timeout Error",
            "body": "Our backend database connection pool is returning HTTP 500 error and system crashed. All users are unable to login right now!"
        },
        {
            "id": 3,
            "subject": "Request for Paid Leave Balance & Maternity Leave Guidelines",
            "body": "Could HR please share my updated PTO leave balance and send the official company maternity leave documentation?"
        },
        {
            "id": 4,
            "subject": "Inquiry on Office Opening Hours for Holiday",
            "body": "Hello, could you let me know your main office operating hours during the upcoming bank holiday?"
        },
        {
            "id": 5,
            "subject": "Vague feedback regarding dashboard interface",
            "body": "The new blue color scheme looks nice, but maybe the button could be slightly bigger or something."
        }
    ]

    print("=" * 70)
    print("UNSEEN TEST TICKETS EVALUATION DEMO")
    print("=" * 70)

    for ticket in test_tickets:
        res = predict_ticket(ticket["subject"], ticket["body"], confidence_threshold=0.60)
        print(f"\n[Ticket #{ticket['id']}]")
        print(f"  Subject         : {res['subject']}")
        print(f"  Predicted Category: {res['raw_predicted_category']}")
        print(f"  Confidence Score: {res['confidence_pct']}")
        print(f"  Priority Tag    : {res['priority']}")
        print(f"  Routing Decision: {res['routing_decision']}")
        print(f"  Class Probs     : {res['class_probabilities']}")
        print("-" * 70)

if __name__ == "__main__":
    run_unseen_ticket_tests()
