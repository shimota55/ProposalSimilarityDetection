import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

PROCESSED_PATH = "data/processed_projects.pkl"
MODEL_PATH = "model/fine_tuned_model_v5"
EMBEDDINGS_PATH = "model/finetuned_embeddings_v5.npy"


def main():
    if not os.path.exists(PROCESSED_PATH):
        raise FileNotFoundError(f"Processed dataset not found: {PROCESSED_PATH}")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Fine-tuned model not found: {MODEL_PATH}")

    df = pd.read_pickle(PROCESSED_PATH)
    if "project_text" not in df.columns:
        raise ValueError("Column 'project_text' not found. Run data_prep.py first.")

    model = SentenceTransformer(MODEL_PATH)
    texts = df["project_text"].astype(str).tolist()

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    os.makedirs("model", exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)

    print(f"Embeddings saved to: {EMBEDDINGS_PATH}")
    print(f"Embeddings shape: {embeddings.shape}")


if __name__ == "__main__":
    main()
  