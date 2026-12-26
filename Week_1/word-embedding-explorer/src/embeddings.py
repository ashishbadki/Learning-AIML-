import gensim.downloader as api

def load_embeddings():
    """
    Load pretrained Glove word embeddings
    """

    print("Loading GloVe embeddings")

    model = api.load("glove-wiki-gigaword-100")

    print("Embeddings loaded successfully")

    return model