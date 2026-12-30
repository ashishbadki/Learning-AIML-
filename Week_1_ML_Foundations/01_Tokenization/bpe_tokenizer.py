from collections import Counter
import re


class BPETokenizer:

    def __init__(self, vocab_size=100):
        self.vocab_size = vocab_size
        self.merges = []
        self.vocab = set()

    def split_words(self, text):
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def get_pair_frequencies(self, word_freqs):
        pair_freqs = Counter()

        for tokens, frequency in word_freqs.items():

            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pair_freqs[pair] += frequency

        return pair_freqs

    def merge_pair(self, pair, word_freqs):

        merged_word_freqs = Counter()

        for tokens, frequency in word_freqs.items():

            new_tokens = []
            i = 0

            while i < len(tokens):

                if (
                    i < len(tokens) - 1
                    and (tokens[i], tokens[i + 1]) == pair
                ):
                    new_tokens.append(tokens[i] + tokens[i + 1])
                    i += 2

                else:
                    new_tokens.append(tokens[i])
                    i += 1

            merged_word_freqs[tuple(new_tokens)] += frequency

        return merged_word_freqs

    def train(self, text):

        words = self.split_words(text)

        word_freqs = Counter(
            tuple(word)
            for word in words
        )

        self.vocab = {
            token
            for word in word_freqs
            for token in word
        }

        while len(self.vocab) < self.vocab_size:

            pair_freqs = self.get_pair_frequencies(word_freqs)

            if not pair_freqs:
                break

            # Deterministic tie-breaking
            best_pair = max(
                pair_freqs,
                key=lambda pair: (pair_freqs[pair], pair)
            )

            word_freqs = self.merge_pair(
                best_pair,
                word_freqs
            )

            merged_token = best_pair[0] + best_pair[1]

            self.merges.append(best_pair)
            self.vocab.add(merged_token)

        return self

    def encode(self, text):

        words = self.split_words(text)
        result = []

        for word in words:

            tokens = list(word)

            for pair in self.merges:

                new_tokens = []
                i = 0

                while i < len(tokens):

                    if (
                        i < len(tokens) - 1
                        and (tokens[i], tokens[i + 1]) == pair
                    ):
                        new_tokens.append(
                            tokens[i] + tokens[i + 1]
                        )
                        i += 2

                    else:
                        new_tokens.append(tokens[i])
                        i += 1

                tokens = new_tokens

            result.extend(tokens)

        return result