import re

def preprocess_text(text):
    """ Clean text and convert it to lowercase. """
    text = text.lower()  # Convert to lowercase

    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)  # Remove punctuation

    #tokenization
    tokens = text.split()  # Split text into words

    return tokens

