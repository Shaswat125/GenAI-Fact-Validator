import torch
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cross-encoder/nli-deberta-v3-xsmall"

# Force completely offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME,  local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, local_files_only=True)

test_cases = [
    # ---------------- ENTAILMENT ----------------
    (
        "A man is riding a bicycle through a busy street.",
        "A person is riding a bike."
    ),
    (
        "The little girl is eating an apple.",
        "A child is eating fruit."
    ),
    (
        "John bought a brand new laptop yesterday.",
        "John purchased a computer."
    ),
    (
        "The meeting starts at 9 AM tomorrow.",
        "The meeting is scheduled for tomorrow morning."
    ),
    (
        "A chef is preparing pasta in the restaurant kitchen.",
        "Someone is cooking food."
    ),

    # ---------------- NEUTRAL ----------------
    (
        "A woman is reading a book in the library.",
        "She borrowed the book yesterday."
    ),
    (
        "The dog is sleeping on the sofa.",
        "The dog is tired."
    ),
    (
        "The company announced a new smartphone.",
        "The smartphone will become the best-selling phone."
    ),
    (
        "A student is writing notes during class.",
        "The student will score the highest marks."
    ),
    (
        "A family is having dinner together.",
        "They are celebrating a birthday."
    ),

    # ---------------- CONTRADICTION ----------------
    (
        "The car is parked outside the house.",
        "The car is inside the garage."
    ),
    (
        "Sarah is wearing a red dress.",
        "Sarah is wearing a blue dress."
    ),
    (
        "The store is open today.",
        "The store is closed today."
    ),
    (
        "A man is swimming in the ocean.",
        "Nobody is in the water."
    ),
    (
        "It is raining heavily outside.",
        "The weather is completely dry."
    ),
]

import torch

for i, (premise, hypothesis) in enumerate(test_cases, start=1):

    inputs = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=1)[0]

    pred_id = probs.argmax().item()
    pred_label = model.config.id2label[pred_id]

    print("=" * 70)
    print(f"Example {i}")
    print("Premise   :", premise)
    print("Hypothesis:", hypothesis)
    print(f"Prediction: {pred_label}")

    for idx, label in model.config.id2label.items():
        print(f"{label:15}: {probs[idx]:.4f}")

    print('\n\n')