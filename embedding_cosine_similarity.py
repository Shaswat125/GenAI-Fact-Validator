# Building an embedding model :
import os
from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "BAAI/bge-base-en-v1.5"

def load_embedding_model():
    """
    Load the embedding model once.
    """

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    model=SentenceTransformer(MODEL_NAME)

    return model

def embed_batch(model, texts):
    """
     Generate embeddings for one text or multiple texts. Model.encode accepts both
    """

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=False
    )

    return embeddings

def embedding_dimension(model):
    """
    Return embedding dimension.
    """

    return model.get_sentence_embedding_dimension()

def normalize_embeddings(vectors):
    """
    Normalize multiple embeddings.
    """

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms

def compare_embeddings(model, reference_truth, ai_generated):
    embeddings=embed_batch(model, [reference_truth, ai_generated])
    reference_embedding = embeddings[0]
    generated_embedding = embeddings[1]

    similarity = np.dot(
        reference_embedding,
        generated_embedding
    )
    # print(reference_embedding, '\n', generated_embedding)
    return {
        "similarity_score": float(similarity),
        "reference_embedding": reference_embedding,
        "generated_embedding": generated_embedding
    }

if __name__=="__main__":
    model = load_embedding_model()

    test_cases = [
        (
            "Raj has a pet which is a cat and she always climbs the cupboard",
            "Raj does not have a pet that climbs any cupboard"
        ),
        (
            "Paris is the capital of France.",
            "France's capital city is Paris."
        ),
        (
            "The cat is sleeping on the couch.",
            "A dog is barking outside."
        )
    ]

    for i, (reference, generated) in enumerate(test_cases, start=1):

        result = compare_embeddings(
            model,
            reference,
            generated
        )

        print("=" * 70)
        print(f"Example {i}")
        print(f"Reference : {reference}")
        print(f"Generated : {generated}")
        print(f"Similarity: {result['similarity_score']:.4f}")
        print()