import os
import json
import time
import torch
import re

from transformers import AutoTokenizer, AutoModelForCausalLM


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_NAME = os.getenv("MODEL_NAME", "gpt2")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# LOAD MODEL
# ==========================================

def load_model():

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading language model...")

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    model.to(DEVICE)
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Model loaded successfully!")

    return tokenizer, model


# ==========================================
# LOAD GOLDEN QUESTIONS
# ==========================================

def load_golden():

    file_path = "golden.json"

    if not os.path.exists(file_path):
        raise FileNotFoundError("golden.json not found!")

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        data = data.get("questions", data)

    if isinstance(data, dict):
        result = []

        for question, value in data.items():

            if isinstance(value, dict):
                item = value.copy()
                item.setdefault("question", question)
            else:
                item = {
                    "question": question,
                    "answer": str(value)
                }

            result.append(item)

        return result

    return data


# ==========================================
# TOKENIZATION
# ==========================================

def encode(tokenizer, text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    return {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }


# ==========================================
# TEXT GENERATION
# ==========================================

def generate(tokenizer, model, question, settings, seed=0):

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    inputs = encode(tokenizer, question)

    greedy = settings.get("greedy", False)

    generation_settings = {
        "max_new_tokens": 80,
        "pad_token_id": tokenizer.eos_token_id,
        "do_sample": not greedy
    }

    if not greedy:

        generation_settings.update({
            "temperature": max(
                float(settings.get("temperature", 0.7)),
                0.01
            ),
            "top_k": int(settings.get("top_k", 0)),
            "top_p": float(settings.get("top_p", 1.0))
        })

    with torch.no_grad():

        output = model.generate(
            **inputs,
            **generation_settings
        )

    new_tokens = output[0][inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    return answer.strip()


# ==========================================
# ANSWER EVALUATION
# ==========================================

def label(item, answer):

    if not item:
        return "not in golden set"

    expected = (
        item.get("answer")
        or item.get("expected")
        or item.get("reference")
        or item.get("output")
        or ""
    )

    if not expected:
        return "no reference answer"

    expected = str(expected).lower().strip()
    answer = str(answer).lower().strip()

    if not answer:
        return "empty response"

    if expected == answer:
        return "exact match"

    expected_words = set(re.findall(r"\w+", expected))
    answer_words = set(re.findall(r"\w+", answer))

    if not expected_words:
        return "not evaluated"

    overlap = len(expected_words & answer_words) / len(expected_words)

    if overlap >= 0.7:
        return "good match"

    elif overlap >= 0.3:
        return "partial match"

    return "low match"


# ==========================================
# DEVICE INFORMATION
# ==========================================

def get_device():

    return str(DEVICE)