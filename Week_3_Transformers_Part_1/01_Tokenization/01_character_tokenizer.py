class CharacterTokenizer:

    def __init__(self, text):
        self.vocabulary = sorted(set(text))

        #Assigning each character a numerical ID
        self.char_to_id = {
            char : index
            for index, char in enumerate(self.vocabulary)
        }

        # Reverse mapping
        self.id_to_char = {
            index: char
            for char, index in self.char_to_id.items()
        }


    def encode(self, text):
        return [
            self.char_to_id[char]
            for char in text
        ]


    def decode(self, token_ids):
        return "".join(
            self.id_to_char[token_id]
            for token_id in token_ids
        )


text = "hello world"

tokenizer = CharacterTokenizer(text)

encoded = tokenizer.encode(text)
decoded = tokenizer.decode(encoded)

print("Vocabulary:", tokenizer.vocabulary)
print("Encoded:", encoded)
print("Decoded:", decoded)
