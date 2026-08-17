import re
import pandas as pd

def combine_subject_body(subject: str, body: str) -> str:
    """
    Safely combines subject and body into a single text representation.
    Handles None / NaN values gracefully.
    """
    subj = str(subject) if pd.notna(subject) else ""
    msg = str(body) if pd.notna(body) else ""
    
    subj = subj.strip()
    msg = msg.strip()
    
    if subj and msg:
        return f"{subj} {msg}"
    elif subj:
        return subj
    elif msg:
        return msg
    else:
        return ""

def clean_text(text: str) -> str:
    """
    Standard text normalization pipeline:
    1. Converts text to lowercase.
    2. Strips special control characters/unusual punctuation while keeping alphanumeric text and spaces.
    3. Normalizes multiple spaces into a single space.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove noise / non-alphanumeric characters except basic whitespace
    # Keep alphanumeric characters and standard spaces
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    
    # 3. Collapse multiple whitespace characters into single space
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocesses a DataFrame containing 'subject' and 'body' columns.
    Creates a new 'cleaned_text' column used for feature extraction.
    """
    df_copy = df.copy()
    
    # Handle missing values in subject or body
    df_copy['subject'] = df_copy['subject'].fillna('')
    df_copy['body'] = df_copy['body'].fillna('')
    
    # Combine subject and body
    combined = df_copy.apply(lambda row: combine_subject_body(row['subject'], row['body']), axis=1)
    
    # Clean text
    df_copy['cleaned_text'] = combined.apply(clean_text)
    
    return df_copy

if __name__ == "__main__":
    test_subject = "URGENT: Invoice #94021 Payment Failed!!!"
    test_body = "  Please check my account status immediately...  "
    combined_raw = combine_subject_body(test_subject, test_body)
    cleaned = clean_text(combined_raw)
    print(f"Raw Combined : {combined_raw}")
    print(f"Cleaned Text : {cleaned}")
