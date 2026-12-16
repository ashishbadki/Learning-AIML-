# Mini NLP Sentiment Analyzer

A small, rule-based NLP project that classifies an English sentence as **Positive**, **Negative**, or **Neutral**. It demonstrates the core steps behind a simple sentiment-analysis pipeline without external libraries.

## Features

- Converts input text to lowercase and removes punctuation.
- Tokenizes text into individual words.
- Scores words using built-in positive and negative dictionaries.
- Handles negation words such as `not`, `never`, and `dont` by reversing the next detected sentiment word.
- Returns the cleaned tokens, numerical score, and final sentiment label.

## Project structure

```text
Challenge_1/
├── main.py                 # Interactive command-line application
├── sentiment.py            # Sentiment scoring and classification logic
├── textProcessor.py        # Text cleaning and tokenization
├── problemStatement.txt    # Challenge requirements
└── README.md
```

## Run the project

From this folder, run:

```bash
python main.py
```

Enter a sentence when prompted. Type `exit` to close the program.

```text
===== MINI NLP ENGINE =====

Enter your sentence (or exit): I love this product, it is amazing!

Analyzed Result:
Tokens: ['i', 'love', 'this', 'product', 'it', 'is', 'amazing']
Score: 2
Sentiment: Positive
```

## How scoring works

Each matched positive word adds `+1`; each matched negative word adds `-1`.

| Final score | Classification |
|---:|---|
| Greater than 0 | Positive |
| Less than 0 | Negative |
| 0 | Neutral |

For example, `not good` produces a score of `-1`, while `not bad` produces a score of `+1`.

## Use as a module

```python
from sentiment import analyze_sentiment

result = analyze_sentiment("The service was not terrible")
print(result)
# {'sentiment': 'Positive', 'score': 1, ...}
```

`analyze_sentiment()` returns a dictionary with:

- `sentiment`: `Positive`, `Negative`, or `Neutral`
- `score`: total dictionary-based sentiment score
- `tokens`: preprocessed list of words

## Current limitations

This is an educational rule-based system. Its vocabulary is intentionally small, so it does not understand context, sarcasm, word intensity, or every form of negation. The word dictionaries in `sentiment.py` can be expanded to improve coverage.

## Next step

The follow-up challenge is to replace or compare this dictionary approach with a machine-learning classifier using TF-IDF and Multinomial Naive Bayes.
