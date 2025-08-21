import os
import pandas as pd
from gtts import gTTS
from rapidfuzz import process, fuzz
import csv
# -----------------------
# Paths
# -----------------------
FAQ_PATH = "data/faq.csv"
CORR_PATH = "data/corrections.csv"
LOG_PATH = "data/logs.csv"
# -----------------------
# Build Knowledge Base
# -----------------------
def build_knowledge_base():
    """
    Loads FAQ knowledge base and corrections.
    Returns: (faq_df, corr_map)
    """
    # Load FAQ
    if os.path.exists(FAQ_PATH):
        faq_df = pd.read_csv(FAQ_PATH)
    else:
        # fallback demo
        faq_df = pd.DataFrame(
            [
                {"utterance": "hello", "response": "Hi there! How can I help you?"},
                {"utterance": "what is your name", "response": "I am your AI assistant."},
            ]
        )

    # Normalize FAQ utterances for case-insensitive matching
    faq_df["utterance_norm"] = faq_df["utterance"].str.lower().str.strip()

    # Load corrections
    if os.path.exists(CORR_PATH):
        corr_df = pd.read_csv(CORR_PATH)
        corr_map = dict(zip(corr_df["user_input"].str.lower(), corr_df["correction"]))
    else:
        corr_map = {}

    return faq_df, corr_map


# -----------------------
# AI Response
# -----------------------
def get_ai_response(user_input, faq_df, corr_map):
    """
    Retrieval-based response:
    - Check corrections first
    - Then FAQ lookup (fuzzy)
    - Else fallback
    """
    user_input_norm = user_input.lower().strip()

    # 1️⃣ Corrections lookup
    if user_input_norm in corr_map:
        return corr_map[user_input_norm]

    # 2️⃣ FAQ fuzzy lookup
    if not faq_df.empty:
        match, score, idx = process.extractOne(
            user_input_norm,
            faq_df["utterance_norm"],
            scorer=fuzz.token_sort_ratio,
            score_cutoff=70,
            processor=None
        ) or (None, 0, None)
        if match and idx is not None:
            return faq_df.iloc[idx]["response"]

    # 3️⃣ Fallback
    return f"I heard you say: {user_input}. (Default AI response)"


def best_answer(user_input, faq_df, corr_map):
    """
    Used for CLI demo
    """
    user_input_norm = user_input.lower().strip()

    # 1️⃣ Corrections lookup
    if user_input_norm in corr_map:
        return corr_map[user_input_norm], "correction"

    # 2️⃣ FAQ fuzzy lookup
    if not faq_df.empty:
        match, score, idx = process.extractOne(
            user_input_norm,
            faq_df["utterance_norm"],
            scorer=fuzz.token_sort_ratio,
            score_cutoff=70,
            processor=None
        ) or (None, 0, None)
        if match and idx is not None:
            return faq_df.iloc[idx]["response"], "faq"

    # 3️⃣ Fallback
    return f"I heard you say: {user_input}. (Default AI response)", "default"



# -----------------------
# Save User Correction
# -----------------------
def save_correction(user_input, correction):
    """
    Saves user correction into corrections.csv
    """
    user_input_norm = user_input.lower().strip()

    # Load existing corrections
    if os.path.exists(CORR_PATH):
        corr_df = pd.read_csv(CORR_PATH)
    else:
        corr_df = pd.DataFrame(columns=["user_input", "correction"])

    # Update existing or append
    if user_input_norm in corr_df["user_input"].values:
        corr_df.loc[corr_df["user_input"] == user_input_norm, "correction"] = correction
    else:
        corr_df = pd.concat(
            [corr_df, pd.DataFrame([{"user_input": user_input_norm, "correction": correction}])],
            ignore_index=True,
        )

    corr_df.to_csv(CORR_PATH, index=False)


# -----------------------
# Text to Speech
# -----------------------
def text_to_speech(text, filename="response.mp3"):
    """
    Converts text to speech using gTTS
    Returns: file path
    """
    tts = gTTS(text=text, lang="en")
    tts.save(filename)
    return filename

def append_log(user_input, ai_response, correct=None, correction=None):
    log_entry = {
        "user_input": user_input,
        "ai_response": ai_response,
        "correct": True if correct == 1 or correct is True else False if correct == 0 else None,
        "correction": correction
    }

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    # File exists but may be empty
    if os.path.exists(LOG_PATH) and os.path.getsize(LOG_PATH) > 0:
        logs_df = pd.read_csv(LOG_PATH)
    else:
        logs_df = pd.DataFrame(columns=log_entry.keys())

    logs_df = pd.concat([logs_df, pd.DataFrame([log_entry])], ignore_index=True)
    logs_df.to_csv(LOG_PATH, index=False)