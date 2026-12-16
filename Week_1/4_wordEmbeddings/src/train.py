
from gensim.models import Word2Vec
from pathlib import Path

from dataLoader import load_dataset


# Locate project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model storage directory
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "word2vec.model"


def train_model():

    # Load tokenized sentences
    sentences = load_dataset()

    print("Training Word2Vec model...")

    # Initialize Word2Vec
    model = Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=1,
        sg=1,
        workers=4,
        epochs=100
    )

    # Save trained model
    model.save(str(MODEL_PATH))

    print("\nModel trained successfully!")
    print("Vocabulary size:", len(model.wv))
    print("Vector dimensions:", model.vector_size)
    print("Model saved at:", MODEL_PATH)

    # print("\nKing embedding:")
    # print(model.wv["king"])

    # print("\nSimilar words to king:")
    # print(model.wv.most_similar("king", topn=5))

    return model


if __name__ == "__main__":
    train_model()
