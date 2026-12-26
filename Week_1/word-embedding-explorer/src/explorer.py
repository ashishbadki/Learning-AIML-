
from src.similarity import cosine_similarity


class WordEmbeddingExplorer:

    def __init__(self, model):
        self.model = model

    def get_vector(self, word):

        if word not in self.model:
            raise ValueError(
                f"Word '{word}' not found in vocabulary"
            )

        return self.model[word]

    def compare_words(self, word1, word2):

        vector1 = self.get_vector(word1)
        vector2 = self.get_vector(word2)

        return cosine_similarity(vector1, vector2)

    def find_similar_words(self, word, top_n=5):

        self.get_vector(word)

        return self.model.most_similar(
            word,
            topn=top_n
        )

    def word_analogy(self, positive, negative):

        for word in positive + negative:
            self.get_vector(word)

        return self.model.most_similar(
            positive=positive,
            negative=negative,
            topn=5
        )
