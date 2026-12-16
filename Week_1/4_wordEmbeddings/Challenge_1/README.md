# Semantic Word Similarity Analyzer

A small Word2Vec project that learns word embeddings from a sentence corpus and
returns the words most semantically similar to a word entered at the command
line.

## Challenge objective

Generate vector embeddings for words and use cosine similarity to identify
related words. For example, after training on a suitable corpus, a query such
as `king` may return related terms such as `royal`, `queen`, or `kingdom`.

## How it works

1. `src/dataLoader.py` reads `data/semantic_word_similarity_dataset.csv` and
   turns each sentence into lowercase tokens.
2. `src/train.py` trains a skip-gram Word2Vec model and saves it as
   `models/word2vec.model`.
3. `src/similarity.py` calculates cosine similarity between the queried word
   vector and every other vector in the vocabulary.
4. `src/main.py` provides the interactive command-line interface.

## Project structure

```text
.
├── data/
│   └── semantic_word_similarity_dataset.csv  # 500-sentence training corpus
├── models/
│   └── word2vec.model                         # saved trained model
├── src/
│   ├── dataLoader.py                          # dataset loading and tokenization
│   ├── train.py                               # Word2Vec training script
│   ├── similarity.py                          # cosine similarity utilities
│   └── main.py                                # interactive application
├── requirement.txt
└── problemStatement.txt
```

## Requirements

- Python 3.10 or later
- NumPy
- pandas
- gensim

Install the dependencies from the project root:

```powershell
python -m pip install -r requirement.txt
```

> The dependency file is intentionally named `requirement.txt` (singular).

## Run the application

The repository includes a trained model, so start the analyzer with:

```powershell
python src/main.py
```

Enter a word when prompted. Type `exit` to close the program.

```text
Enter a word (or type 'exit' to quit): king

Similar words to 'king':

1. royal           Similarity: ...
2. kingdom         Similarity: ...
...
```

Results depend on the corpus and training run, so exact similarity scores can
vary.

## Train or retrain the model

To build the model from the CSV corpus, run:

```powershell
python src/train.py
```

The training configuration uses a 100-dimensional skip-gram model with a
context window of 5, `min_count=1`, and 100 training epochs. The resulting
model is saved to `models/word2vec.model`.

## Dataset format

The dataset must be a CSV file at
`data/semantic_word_similarity_dataset.csv` containing a `sentence` column:

```csv
sentence_id,sentence
1,The king ruled the kingdom with wisdom and courage.
2,The queen attended the royal ceremony.
```

Rows with an empty `sentence` value are ignored. Tokenization is deliberately
simple: each sentence is converted to lowercase and split on whitespace.

## Troubleshooting

- **`Trained Word2Vec model not found`**: run `python src/train.py` first.
- **`'<word>' is not present in vocabulary`**: query a word that occurs in the
  training dataset, or add examples containing the word and retrain.
- **Import/module errors**: confirm the dependencies were installed with the
  same Python interpreter used to run the scripts.

## Technologies

Python, Gensim Word2Vec, NumPy, pandas, and cosine similarity.
