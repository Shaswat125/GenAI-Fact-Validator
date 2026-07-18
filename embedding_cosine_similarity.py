# Building an embedding model :
import os
from sentence_transformers import SentenceTransformer
import numpy as np
from constants import *



def load_embedding_model():
    """
    Load the embedding model once.
    """

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    model=SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)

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


def find_similarity_score(vector1, vector2, metric="cosine"):

    metric = metric.lower()

    if metric == "cosine":

        numerator = np.dot(vector1, vector2)

        denominator = (
            np.linalg.norm(vector1)
            * np.linalg.norm(vector2)
        )

        return float(numerator / denominator)

    elif metric == "dot":

        return float(np.dot(vector1, vector2))

    elif metric == "euclidean":

        distance = np.linalg.norm(vector1 - vector2)

        # Convert distance into similarity (0-1)
        similarity = 1 / (1 + distance)

        return float(similarity)

    else:
        raise ValueError(
            f"Unsupported similarity metric: {metric}"
        )

def compare_embeddings(model, reference_truth, ai_generated, metric="cosine"):
    embeddings=embed_batch(model, [reference_truth, ai_generated])
    reference_embedding = embeddings[0]
    generated_embedding = embeddings[1]

    similarity = find_similarity_score(
        reference_embedding,
        generated_embedding,
        metric
    )
    # print(reference_embedding, '\n', generated_embedding)
    return {
        "similarity_score": float(similarity),
        "reference_embedding": reference_embedding,
        "generated_embedding": generated_embedding,
        "metric":metric
    }

if __name__=="__main__":
    em_model = load_embedding_model()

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
            em_model,
            reference,
            generated, 
            metric="cosine"
        )

        print("=" * 70)
        print(f"Example {i}")
        print(f"Reference : {reference}")
        print(f"Generated : {generated}")
        print(f"Similarity: {result['similarity_score']:.4f}")
        print()