from textProcessor import preprocess_text


POSITIVE_WORDS = {
    "good", "great", "amazing",
    "excellent", "love", "happy",
    "like", "wonderful", "fantastic"
}

NEGATIVE_WORDS = {
    "bad", "terrible", "worst",
    "hate", "sad", "angry",
    "disappointed", "poor"
}

NEGATION_WORDS = {
    "not", "never", "no",
    "dont", "doesnt", "didnt",
    "cannot", "isnt", "wasnt"
}


def analyze_sentiment(text: str):
    tokens = preprocess_text(text)

    score = 0
    negate_next = False

    for word in tokens: 

        if word in NEGATION_WORDS: 
            negate_next = True
            continue

        if word in POSITIVE_WORDS:
            value = 1

        elif word in NEGATIVE_WORDS: 
            value = -1

        else:
            continue

        if negate_next:
            value *= -1
            negate_next = False

        score += value

    if score > 0:
        sentiment = "Positive"

    elif score < 0:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    return{
        "sentiment": sentiment, 
        "score": score,
        "tokens": tokens
    }


