from bpe_tokenizer import BPETokenizer
from wordpiece_tokenizer import WordPieceTokenizer


def test_bpe():

    corpus = "low lower lowest low"

    tokenizer = BPETokenizer(vocab_size=15)

    tokenizer.train(corpus)

    tokens = tokenizer.encode("low lower")

    print("\nBPE Results")
    print("Vocabulary:", tokenizer.vocab)
    print("Learned merges:", tokenizer.merges)
    print("Encoded tokens:", tokens)

    assert len(tokens) > 0
    assert all(token in tokenizer.vocab for token in tokens)


def test_wordpiece():

    vocab = [
        "[UNK]",
        "play",
        "##ing",
        "##ed",
        "un",
        "##wanted",
        "want",
    ]

    tokenizer = WordPieceTokenizer(vocab)

    tokens = tokenizer.encode("playing")

    print("\nWordPiece Results")
    print("Encoded tokens:", tokens)

    assert tokens == ["play", "##ing"]


if __name__ == "__main__":

    test_bpe()
    test_wordpiece()

    print("\nAll tests passed!")