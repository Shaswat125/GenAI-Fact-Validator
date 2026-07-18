import torch
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from constants import *

def load_deberta_model(model_name="cross-encoder/nli-deberta-v3-xsmall"):
    MODEL_NAME = model_name

    # Force completely offline mode
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME,  local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, local_files_only=True)
    return tokenizer, model

def tokenize_text(tokenizer, premise, hypothesis):
    """
    Convert the premise and hypothesis into model inputs.
    """

    return tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True
    )


def predict_nli(model, inputs):
    """
    Run inference and return the prediction results.
    """

    with torch.no_grad():
        logits = model(**inputs).logits

    probabilities = torch.softmax(logits, dim=1)[0]

    prediction_id = probabilities.argmax().item()
    prediction = model.config.id2label[prediction_id]

    scores = {
        label: probabilities[idx].item()
        for idx, label in model.config.id2label.items()
    }

    return {
        "prediction": prediction,
        "scores": scores
    }


if __name__ == "__main__":

    tokenizer, model = load_deberta_model(DEBERTA_MODEL_NAME)
    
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

    for index, (premise, hypothesis) in enumerate(test_cases, start=1):

        inputs = tokenize_text(
            tokenizer,
            premise,
            hypothesis
        )

        result = predict_nli(
            model,
            inputs
        )

        print("=" * 70)
        print(f"Example {index}")
        print(f"Premise    : {premise}")
        print(f"Hypothesis : {hypothesis}")
        print(f"Prediction : {result['prediction']}")
        print()

        for label, score in result["scores"].items():
            print(f"{label:<15}: {score:.4f}")

        print()