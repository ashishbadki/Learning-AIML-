
import numpy as np
from gensim.models import Word2Vec
from pathlib import Path


# Locate trained model
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "word2vec.model"


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained Word2Vec model not found. Run train.py first."
        )

    return Word2Vec.load(str(MODEL_PATH))


def cosine_similarity(vector_a, vector_b):

    # Calculate dot product
    dot_product = np.dot(vector_a, vector_b)

    # Calculate vector magnitudes
    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)

    # Avoid division by zero
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    # Calculate cosine similarity
    similarity = dot_product / (magnitude_a * magnitude_b)

    return float(similarity)


def find_similar_words(word, model, top_n=5):

    word = word.lower()

    # Check vocabulary
    if word not in model.wv:
        print(f"'{word}' is not present in vocabulary.")
        return []

    # Get input word vector
    target_vector = model.wv[word]

    similarities = []

    # Compare with every other word
    for other_word in model.wv.index_to_key:

        if other_word == word:
            continue

        other_vector = model.wv[other_word]

        score = cosine_similarity(
            target_vector,
            other_vector
        )

        similarities.append((other_word, score))

    # Sort by similarity score
    similarities.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return similarities[:top_n]


if __name__ == "__main__":

    model = load_model()

    input_word = "king"

    results = find_similar_words(
        input_word,
        model,
        top_n=5
    )

    print(f"\nSimilar words to '{input_word}':\n")

    for word, score in results:
        print(f"{word}: {score:.4f}")
