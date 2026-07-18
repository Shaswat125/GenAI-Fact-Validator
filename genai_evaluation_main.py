import json

from deberta_v3_large_test import load_deberta_model, tokenize_text, predict_nli

from embedding_cosine_similarity import load_embedding_model, compare_embeddings

from llm_as_a_judge import llm_judge


def all_genai_output_testing():

    question = (
        "Explain what Python programming language is and where it is commonly used."
    )

    context = """
Python is a high-level programming language designed with readability and simplicity
in mind. It supports procedural, object-oriented, and functional programming paradigms.
Python is extensively used in artificial intelligence, machine learning, web development,
automation, scripting, data science, and scientific computing because of its rich
ecosystem of libraries and frameworks.
"""

    answer = """
Python is an easy-to-read high-level programming language that supports procedural,
functional, and object-oriented programming. It is widely used for AI, machine learning,
web development, automation, scripting, and data science because of its large collection
of libraries and straightforward syntax.
"""

    print("=" * 100)
    print("GENAI EVALUATION FRAMEWORK")
    print("=" * 100)

    print("\nQuestion:\n")
    print(question)

    print("\nReference Context:\n")
    print(context.strip())

    print("\nGenerated Answer:\n")
    print(answer.strip())

    # ======================================================
    # DeBERTa NLI
    # ======================================================

    print("\n" + "=" * 100)
    print("1. DeBERTa NLI Evaluation")
    print("=" * 100)

    tokenizer, deberta_model = load_deberta_model()

    inputs = tokenize_text(
        tokenizer,
        context,
        answer
    )

    deberta_result = predict_nli(
        deberta_model,
        inputs
    )

    print(f"\nPrediction : {deberta_result['prediction']}\n")

    for label, score in deberta_result["scores"].items():
        print(f"{label:<18}: {score:.4f}")

    # ======================================================
    # Semantic Similarity
    # ======================================================

    print("\n" + "=" * 100)
    print("2. Semantic Similarity")
    print("=" * 100)

    embedding_model = load_embedding_model()

    similarity_result = compare_embeddings(
        embedding_model,
        context,
        answer,
        metric="cosine"
    )

    print(f"Metric      : {similarity_result['metric']}")
    print(f"Similarity  : {similarity_result['similarity_score']:.4f}")

    # ======================================================
    # LLM Judge
    # ======================================================

    print("\n" + "=" * 100)
    print("3. LLM as a Judge")
    print("=" * 100)

    llm_result = llm_judge(
        question=question,
        context=context,
        answer=answer,
    )

    print(json.dumps(llm_result, indent=4))

    # ======================================================
    # Summary
    # ======================================================

    print("\n" + "=" * 100)
    print("FINAL SUMMARY")
    print("=" * 100)

    print(f"DeBERTa Prediction : {deberta_result['prediction']}")
    print(f"Cosine Similarity  : {similarity_result['similarity_score']:.4f}")

    if isinstance(llm_result, dict):
        print(f"LLM Judge Score    : {llm_result.get('correctness_percent', 'N/A')}")


if __name__ == "__main__":
    all_genai_output_testing()