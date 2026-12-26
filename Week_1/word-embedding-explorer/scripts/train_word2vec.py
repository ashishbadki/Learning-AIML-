from gensim.models import Word2Vec


sentences = [
    ["king", "queen", "royal", "palace"],
    ["king", "prince", "royal", "kingdom"],
    ["queen", "princess", "royal", "palace"],

    ["cat", "dog", "animal", "pet"],
    ["dog", "puppy", "animal", "pet"],
    ["cat", "kitten", "animal", "pet"],

    ["apple", "orange", "fruit", "food"],
    ["banana", "apple", "fruit", "food"],
    ["orange", "grape", "fruit", "food"]
]


model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=1,
    workers=1,
    sg=1,
    seed=42,
    epochs=100
)

cbow_model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=1,
    workers=1,
    sg=0,
    seed=42,
    epochs=100
)

skipgram_model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=1,
    workers=1,
    sg=1,
    seed=42,
    epochs=100
)


print(model.wv["king"])
print(model.wv.most_similar("king", topn=3))
print("\n------CBOW Model------")
print(cbow_model.wv.most_similar("king", topn=5))
print("\n===== SKIP-GRAM =====")
print(skipgram_model.wv.most_similar("king", topn=5))
