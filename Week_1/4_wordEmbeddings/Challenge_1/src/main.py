
from similarity import load_model, find_similar_words


def main():

    print("=" * 45)
    print("      SEMANTIC WORD SIMILARITY ANALYZER")
    print("=" * 45)

    # Load trained Word2Vec model
    model = load_model()

    print("\nModel loaded successfully!")
    print("Vocabulary size:", len(model.wv))

    while True:

        word = input(
            "\nEnter a word (or type 'exit' to quit): "
        ).strip().lower()

        # Exit application
        if word == "exit":
            print("\nThank you for using the analyzer!")
            break

        # Validate input
        if not word:
            print("Please enter a valid word.")
            continue

        # Find similar words
        results = find_similar_words(
            word,
            model,
            top_n=5
        )

        if not results:
            print("No similar words found.")
            continue

        print(f"\nSimilar words to '{word}':\n")

        for index, (similar_word, score) in enumerate(
            results,
            start=1
        ):
            print(
                f"{index}. {similar_word:<15} "
                f"Similarity: {score:.4f}"
            )


if __name__ == "__main__":
    main()
