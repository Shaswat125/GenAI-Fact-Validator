import torch
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cross-encoder/nli-deberta-v3-xsmall"

# Force completely offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME,  local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, local_files_only=True)

premise = """
Paris is the capital city of France.
"""

hypothesis = """
France's capital is Paris.
"""

inputs = tokenizer(
    premise,
    hypothesis,
    return_tensors="pt",
    truncation=True
)

with torch.no_grad():
    logits = model(**inputs).logits

scores = torch.softmax(logits, dim=1)[0]

percentages = scores * 100

for i, percentage in enumerate(percentages):
    label = model.config.id2label[i]
    print(f"{label}: {percentage.item():.2f}%")

results = {
    model.config.id2label[i]: f"{(score * 100).item():.2f}%"
    for i, score in enumerate(scores)
}

print(results)