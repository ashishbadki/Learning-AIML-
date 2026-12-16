from sentiment import analyze_sentiment

print("===== MINI NLP ENGINE =====")

while True:

    text = input("\nEnter your sentence (or exit): ")

    if text.lower() == "exit":
        break

    result = analyze_sentiment(text)

    print("\nAnalyzed Result: ")

    print("Tokens:", result["tokens"])

    print("Score:", result["score"])

    print("Sentiment:", result["sentiment"])
