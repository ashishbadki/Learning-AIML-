from pathlib import Path
import pandas as pd

#Locate project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Locate CSV dataset
DATA_PATH = BASE_DIR / "data" / "semantic_word_similarity_dataset.csv"

def load_dataset():

    #Check whether dataset exists
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
    )

    #Read CSV
    df = pd.read_csv(DATA_PATH)

    #Validate required column 
    if "sentence" not in df.columns:
        raise ValueError(
            "CSV must contain a 'sentence' column"
        )

    #Remove missing sentences
    df = df.dropna(subset=["sentence"])

    #Convert senteces into lowerCase
    sentences = [
        sentence.lower().split()
        for sentence in df["sentence"]
    ]

    return sentences

if __name__ == "__main__":
    sentences = load_dataset()

    print("Dataset loaded successfully!")
    print("Total sentences:", len(sentences))

    print("\nFirst tokenized sentence:")
    print(sentences[0])
