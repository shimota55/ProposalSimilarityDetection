import os
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, f1_score

TEST_PAIRS_PATH = "data/project_similarity_pairs_real_2000.csv"
BASE_MODEL = "all-mpnet-base-v2"
FINE_TUNED_MODEL = "model/fine_tuned_model_v5"
THRESHOLD = 0.75

REQUIRED_COLUMNS = ["anchor_text", "candidate_text", "label", "split"]


def validate_required_columns(df, required_columns):
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def validate_labels(df):
    valid_labels = {0, 1}
    found_labels = set(df["label"].dropna().astype(int).unique())

    if not found_labels.issubset(valid_labels):
        raise ValueError(
            f"Invalid labels found: {found_labels}. Labels must be only 0 or 1."
        )


def validate_splits(df):
    valid_splits = {"train", "val", "test"}
    found_splits = set(df["split"].dropna().astype(str).str.strip().unique())

    if not found_splits.issubset(valid_splits):
        raise ValueError(
            f"Invalid split values found: {found_splits}. Allowed values: {valid_splits}"
        )

    if "test" not in found_splits:
        raise ValueError("No 'test' split found in pairs file.")


def evaluate_model(model_name: str, df_test: pd.DataFrame):
    model = SentenceTransformer(model_name)

    y_true = []
    y_pred = []

    for _, row in df_test.iterrows():
        emb = model.encode(
            [str(row["anchor_text"]), str(row["candidate_text"])],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        score = float(cosine_similarity([emb[0]], [emb[1]])[0][0])
        pred = 1 if score >= THRESHOLD else 0

        y_true.append(int(row["label"]))
        y_pred.append(pred)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def main():
    if not os.path.exists(TEST_PAIRS_PATH):
        raise FileNotFoundError(f"Pairs file not found: {TEST_PAIRS_PATH}")

    if not os.path.exists(FINE_TUNED_MODEL):
        raise FileNotFoundError(f"Fine-tuned model not found: {FINE_TUNED_MODEL}")

    df = pd.read_csv(TEST_PAIRS_PATH)

    # Required checks
    validate_required_columns(df, REQUIRED_COLUMNS)
    validate_labels(df)
    validate_splits(df)

    df_test = df[df["split"] == "test"].copy()

    if df_test.empty:
        raise ValueError("No test rows found in pairs file.")

    print("=" * 60)
    print("MODEL EVALUATION REPORT")
    print("=" * 60)
    print(f"Test rows: {len(df_test)}")
    print(f"Threshold: {THRESHOLD}")
    print()

    print("Evaluating base model...")
    base_scores = evaluate_model(BASE_MODEL, df_test)

    print("Evaluating fine-tuned model...")
    tuned_scores = evaluate_model(FINE_TUNED_MODEL, df_test)

    accuracy_improvement = tuned_scores["accuracy"] - base_scores["accuracy"]
    f1_improvement = tuned_scores["f1"] - base_scores["f1"]

    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Base Model Accuracy       : {base_scores['accuracy']:.4f}")
    print(f"Base Model F1             : {base_scores['f1']:.4f}")
    print("-" * 60)
    print(f"Fine-Tuned Accuracy       : {tuned_scores['accuracy']:.4f}")
    print(f"Fine-Tuned F1             : {tuned_scores['f1']:.4f}")
    print("-" * 60)
    print(f"Accuracy Improvement      : {accuracy_improvement:+.4f}")
    print(f"F1 Improvement            : {f1_improvement:+.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()