from src.embeddings import load_embeddings
from src.explorer import WordEmbeddingExplorer

def main():

    model = load_embeddings()

    print("Model loaded:", model is not None)

    explorer = WordEmbeddingExplorer(model)

    while True:
        print("\n===== WORD EMBEDDING EXPLORER =====")

        print("1. View word vector")
        print("2. Compare two words")
        print("3. Find similar words")
        print("4. Word analogy")
        print("5. Exit")

        choice = input("Enter your choice: ")

        try:

            if choice == "1":

                word = input("Enter word: ").lower()

                vector = explorer.get_vector(word)

                print("\nVector representation:")
                print(vector)

                print("Dimensions:", len(vector))

            elif choice == "2":

                word1 = input("First word: ").lower()
                word2 = input("Second word: ").lower()

                score = explorer.compare_words(
                    word1,
                    word2
                )

                print("\nCosine Similarity:", score)

            elif choice == "3":

                word = input("Enter word: ").lower()

                results = explorer.find_similar_words(word)

                print("\nSimilar words:")

                for result, score in results:
                    print(result, ":", round(score, 4))

            elif choice == "4":

                positive = ["king", "woman"]
                negative = ["man"]

                results = explorer.word_analogy(
                    positive,
                    negative,
                )

                print("\nAnalogy results:")

                for word, score in results:
                    print(word, ":", round(score, 4))

            elif choice == "5":

                print("Exiting Explorer...")
                break

            else:

                print("Invalid choice!")

        except ValueError as error:

            print("Error:", error)


if __name__ == "__main__":
    main()
