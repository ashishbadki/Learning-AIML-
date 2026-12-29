class WordPieceTokenizer:

    def __init__(self, vocab):
        self.vocab = set(vocab)
        self.unknown_token = "[UNK]"

    def tokenize_word(self, word):

        tokens = []
        start = 0

        while start < len(word):

            end = len(word)
            current_token = None

            while start < end:

                substring = word[start:end]

                if start > 0:
                    substring = "##" + substring

                if substring in self.vocab:
                    current_token = substring
                    break

                end -= 1

            if current_token is None:
                return [self.unknown_token]

            tokens.append(current_token)
            start = end

        return tokens

    def encode(self, text):

        words = text.lower().split()

        result = []

        for word in words:
            result.extend(self.tokenize_word(word))

        return result