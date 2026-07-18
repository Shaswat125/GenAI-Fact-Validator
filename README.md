# 🚀 GenAI Evaluation Framework

A modular, extensible framework for evaluating Generative AI responses using multiple complementary evaluation techniques. Instead of relying on a single metric, this project combines **logical reasoning**, **semantic similarity**, and **LLM-based evaluation** to provide a more reliable assessment of generated responses.

---

# Why GenAI Evaluation?

Evaluating Large Language Models is fundamentally different from testing traditional software.

A generated response may:

* Be semantically correct but use different wording.
* Sound fluent while containing factual mistakes.
* Be logically inconsistent with the reference.
* Be partially correct but incomplete.

Because of this, relying on a single evaluation metric often produces misleading results.

This project demonstrates how multiple evaluation methods can be combined to build a stronger evaluation pipeline.

---

# Features

### 🧠 LLM as a Judge

Uses an LLM to evaluate a generated answer against a reference.

Evaluates:

* Correctness
* Completeness
* Relevance
* Clarity
* Reasoning Quality

Returns structured JSON containing scores and reasoning.

---

### ⚖️ DeBERTa-v3 Natural Language Inference (NLI)

Uses Microsoft's DeBERTa-v3 NLI model to determine whether the generated answer:

* Entails the reference
* Is Neutral
* Contradicts the reference

Unlike semantic similarity, this focuses on **logical consistency**.

---

### 📐 Semantic Similarity

Converts text into dense vector embeddings and compares them using configurable similarity metrics.

Currently supports:

* Cosine Similarity
* Dot Product
* Euclidean Similarity

This helps identify responses that express the same meaning using different wording.

---

# Project Structure

```text
GenAI-Evaluation-Framework/
│
├── embedding_model.py
├── deberta_nli.py
├── llm_judge.py
├── main.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Evaluation Pipeline

```text
                   User Question
                         │
                         ▼
              Reference Response
                         │
                         ▼
              Generated Response
                         │
        ┌────────────────┼────────────────┐
        │                │                │
        ▼                ▼                ▼
  DeBERTa NLI     Semantic Similarity    LLM Judge
        │                │                │
        └────────────────┼────────────────┘
                         ▼
              Final Evaluation Results
```

---

# Tech Stack

* Python
* PyTorch
* Hugging Face Transformers
* Sentence Transformers
* Microsoft DeBERTa-v3
* BGE Embedding Models
* NumPy
* Google Gemini

---

# Installation

Clone the repository:

```bash
git clone https://github.com/Shaswat125/GenAI-Fact-Validator.git

cd GenAI-Fact-Validator
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Running the Project

Run:

```bash
python main.py
```

The framework evaluates the generated response using:

1. DeBERTa NLI
2. Semantic Similarity
3. LLM as a Judge

Finally, all evaluation results are displayed in a unified output.

---
