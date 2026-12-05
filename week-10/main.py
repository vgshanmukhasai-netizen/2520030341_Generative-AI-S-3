"""
Experiment 10: BERT vs DistilGPT-2 vs Flan-T5
FastAPI Web Application
"""

import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

# --------------------------------------------------
# CREATE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Experiment 10 - Three Transformer Families - DSA Tutor"
)

BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------
# LOAD TRANSFORMER MODELS
# --------------------------------------------------

print("Loading models...")

print("Loading BERT...")
bert = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

print("Loading DistilGPT-2...")
gpt2 = pipeline(
    "text-generation",
    model="distilgpt2"
)

print("Loading Flan-T5...")

flan_tok = AutoTokenizer.from_pretrained(
    "google/flan-t5-small"
)

flan_model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-small"
)

print("Models ready!")


# --------------------------------------------------
# GOLDEN TEST DATASET
# --------------------------------------------------

GOLDEN = [

    {
        "question": "Which data structure uses LIFO order?",
        "expected": "stack",
        "cloze": "The data structure that uses LIFO order is a [MASK].",
        "stem": "The data structure that uses LIFO order is a"
    },

    {
        "question": "Which data structure uses FIFO order?",
        "expected": "queue",
        "cloze": "The data structure that uses FIFO order is a [MASK].",
        "stem": "The data structure that uses FIFO order is a"
    },

    {
        "question": "Which search halves a sorted array at every step?",
        "expected": "binary",
        "cloze": "The search that halves a sorted array at every step is [MASK] search.",
        "stem": "The search that halves a sorted array at every step is called"
    },

    {
        "question": "Which graph traversal uses a queue?",
        "expected": "breadth",
        "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
        "stem": "The graph traversal that uses a queue is called"
    },

    {
        "question": "A function that calls itself is called what?",
        "expected": "recursive",
        "cloze": "A function that calls itself is called a [MASK] function.",
        "stem": "A function that calls itself is called a"
    }

]


# --------------------------------------------------
# EXECUTION TIME CALCULATION
# --------------------------------------------------

def timed(fn, *args):

    start_time = time.time()

    output = fn(*args)

    execution_time = round(
        (time.time() - start_time) * 1000
    )

    return output, execution_time


# --------------------------------------------------
# BERT MODEL
# --------------------------------------------------

def run_bert(cloze):

    output = bert(
        cloze,
        top_k=3
    )

    return [
        {
            "token": item["token_str"].strip(),
            "p": round(item["score"], 3)
        }
        for item in output
    ]


# --------------------------------------------------
# DISTILGPT-2 MODEL
# --------------------------------------------------

def run_gpt2(stem, max_new_tokens=25):

    output = gpt2(
        stem,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )[0]["generated_text"]

    return output[len(stem):].strip()


# --------------------------------------------------
# FLAN-T5 MODEL
# --------------------------------------------------

def run_flan(prompt, max_new_tokens=40):

    inputs = flan_tok(
        prompt,
        return_tensors="pt"
    )

    output = flan_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens
    )

    return flan_tok.decode(
        output[0],
        skip_special_tokens=True
    )


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

class CompareIn(BaseModel):

    bert_text: str

    text: str

    context: Optional[str] = None


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.get("/")
def home():

    return FileResponse(
        BASE_DIR / "static" / "index.html"
    )


# --------------------------------------------------
# COMPARE THREE MODELS
# --------------------------------------------------

@app.post("/compare")
def compare(body: CompareIn):

    ctx = (body.context or "").strip()

    text = body.text.strip()

    bert_in = f"{ctx} {body.bert_text}".strip()

    if text.endswith("?"):

        gpt2_in = f"{ctx} Question: {text}\nAnswer:".strip()

        flan_in = (
            f"Context: {ctx}\nQuestion: {text}"
            if ctx
            else text
        )

    else:

        gpt2_in = f"{ctx} {text}".strip()

        flan_in = (
            f"Context: {ctx}\n{text}"
            if ctx
            else text
        )

    result = {

        "inputs": {

            "bert": bert_in,

            "gpt2": gpt2_in,

            "flan": flan_in

        }

    }

    # BERT prediction

    if "[MASK]" in bert_in:

        result["bert"], result["bert_ms"] = timed(
            run_bert,
            bert_in
        )

    else:

        result["bert"] = [
            {
                "token": "Add [MASK] to the BERT sentence",
                "p": 0
            }
        ]

        result["bert_ms"] = 0

    # GPT-2 prediction

    result["gpt2"], result["gpt2_ms"] = timed(
        run_gpt2,
        gpt2_in
    )

    # Flan-T5 prediction

    result["flan"], result["flan_ms"] = timed(
        run_flan,
        flan_in
    )

    return result


# --------------------------------------------------
# GOLDEN TEST AND MODEL ACCURACY
# --------------------------------------------------

@app.get("/golden")
def golden():

    rows = []

    score = {

        "bert": 0,

        "gpt2": 0,

        "flan": 0

    }

    for item in GOLDEN:

        # BERT

        bert_answer = run_bert(
            item["cloze"]
        )[0]["token"]

        # GPT-2

        gpt_answer = run_gpt2(
            item["stem"],
            12
        )

        gpt_answer = (
            gpt_answer.split()[0].strip(".,")
            if gpt_answer
            else ""
        )

        # Flan-T5

        flan_answer = run_flan(
            f"Answer the question in one word: {item['question']}",
            10
        ).split()

        flan_answer = (
            flan_answer[0].strip(".,")
            if flan_answer
            else ""
        )

        # CHECK ANSWERS

        hits = {

            "bert": bert_answer.lower().startswith(
                item["expected"]
            ),

            "gpt2": gpt_answer.lower().startswith(
                item["expected"]
            ),

            "flan": flan_answer.lower().startswith(
                item["expected"]
            )

        }

        # UPDATE SCORES

        for model in score:

            score[model] += hits[model]

        # STORE RESULTS

        rows.append({

            "question": item["question"],

            "expected": item["expected"],

            "bert": bert_answer,

            "gpt2": gpt_answer,

            "flan": flan_answer,

            "hits": hits

        })

    return {

        "rows": rows,

        "score": score,

        "total": len(GOLDEN)

    }


# --------------------------------------------------
# RUN SERVER
# --------------------------------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )