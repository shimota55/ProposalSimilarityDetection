import os
import tkinter as tk
from tkinter import messagebox, scrolledtext

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "fine_tuned_model_v5")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "model", "finetuned_embeddings_300_diverse.npy")
PROJECTS_DATA_PATH = (
    r"c:\Users\shaim\Downloads\Telegram Desktop\projects_dataset_300_final_diverse.csv"
)
PAIRS_DATA_PATH = os.path.join(BASE_DIR, "data", "project_similarity_pairs_real_2000.csv")
THRESHOLD = 0.75
TOP_K = 3


class ProjectSimilarityApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Project Similarity Finder")
        self.root.geometry("900x650")

        self.model = None
        self.df = None
        self.embeddings = None
        self.cached_accuracy = None

        self._build_ui()
        self._load_resources()

    def _build_ui(self):
        title_label = tk.Label(self.root, text="Project Title")
        title_label.pack(anchor="w", padx=10, pady=(10, 0))

        self.title_entry = tk.Entry(self.root, width=100)
        self.title_entry.pack(fill="x", padx=10, pady=5)

        desc_label = tk.Label(self.root, text="Project Description")
        desc_label.pack(anchor="w", padx=10, pady=(10, 0))

        self.desc_text = scrolledtext.ScrolledText(self.root, height=8, wrap=tk.WORD)
        self.desc_text.pack(fill="both", padx=10, pady=5)

        button_frame = tk.Frame(self.root)
        button_frame.pack(fill="x", padx=10, pady=10)

        self.search_button = tk.Button(
            button_frame, text="Find Top 3 Similar Projects", command=self.find_similar
        )
        self.search_button.pack(side="left")

        self.accuracy_button = tk.Button(
            button_frame, text="Show Model Accuracy", command=self.show_accuracy
        )
        self.accuracy_button.pack(side="left", padx=10)

        results_label = tk.Label(self.root, text="Results")
        results_label.pack(anchor="w", padx=10)

        self.results_box = scrolledtext.ScrolledText(self.root, height=18, wrap=tk.WORD)
        self.results_box.pack(fill="both", expand=True, padx=10, pady=(5, 10))

    def _load_resources(self):
        required_paths = [MODEL_PATH, PROJECTS_DATA_PATH, PAIRS_DATA_PATH]
        missing = [path for path in required_paths if not os.path.exists(path)]
        if missing:
            missing_text = "\n".join(missing)
            raise FileNotFoundError(f"Missing required files:\n{missing_text}")

        self.model = SentenceTransformer(MODEL_PATH)
        self.df = pd.read_csv(PROJECTS_DATA_PATH)
        required_dataset_columns = {"project_id", "title", "description", "domain"}
        missing_cols = required_dataset_columns - set(self.df.columns)
        if missing_cols:
            raise ValueError(
                "Dataset is missing required columns: "
                + ", ".join(sorted(missing_cols))
            )

        if os.path.exists(EMBEDDINGS_PATH):
            self.embeddings = np.load(EMBEDDINGS_PATH)
        else:
            corpus_texts = (
                self.df["title"].fillna("")
                + " "
                + self.df["description"].fillna("")
            ).astype(str)
            self.embeddings = self.model.encode(
                corpus_texts.tolist(), convert_to_numpy=True, normalize_embeddings=True
            )
            np.save(EMBEDDINGS_PATH, self.embeddings)

        if len(self.df) != len(self.embeddings):
            raise ValueError("Dataset rows and embeddings count do not match.")

    def _build_query(self, title: str, description: str) -> str:
        return f"Title: {title.strip()} | Description: {description.strip()}"

    def find_similar(self):
        title = self.title_entry.get().strip()
        description = self.desc_text.get("1.0", tk.END).strip()

        if not title and not description:
            messagebox.showwarning(
                "Input required", "Please provide at least a title or description."
            )
            return

        query_text = self._build_query(title, description)
        query_embedding = self.model.encode(
            [query_text], convert_to_numpy=True, normalize_embeddings=True
        )

        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        top_indices = np.argsort(scores)[-TOP_K:][::-1]

        self.results_box.delete("1.0", tk.END)
        self.results_box.insert(tk.END, "Top 3 Similar Projects\n")
        self.results_box.insert(tk.END, "=" * 60 + "\n")

        for rank, idx in enumerate(top_indices, start=1):
            row = self.df.iloc[int(idx)]
            similarity = float(scores[idx]) * 100.0

            self.results_box.insert(tk.END, f"{rank}) {row.get('title', 'N/A')}\n")
            self.results_box.insert(
                tk.END, f"   Project ID: {row.get('project_id', 'N/A')}\n"
            )
            self.results_box.insert(tk.END, f"   Domain: {row.get('domain', 'N/A')}\n")
            self.results_box.insert(tk.END, f"   Similarity: {similarity:.2f}%\n")
            self.results_box.insert(tk.END, "-" * 60 + "\n")

        if self.cached_accuracy is not None:
            self.results_box.insert(
                tk.END, f"\nFine-tuned model accuracy (test split): {self.cached_accuracy:.2f}%\n"
            )
        else:
            self.results_box.insert(
                tk.END,
                "\nModel accuracy not computed yet. Click 'Show Model Accuracy'.\n",
            )

    def calculate_accuracy(self) -> float:
        if self.cached_accuracy is not None:
            return self.cached_accuracy

        pairs_df = pd.read_csv(PAIRS_DATA_PATH)
        test_df = pairs_df[pairs_df["split"].astype(str).str.strip() == "test"].copy()
        if test_df.empty:
            raise ValueError("No test rows found in pair dataset.")

        y_true = test_df["label"].astype(int).tolist()
        y_pred = []

        for _, row in test_df.iterrows():
            emb = self.model.encode(
                [str(row["anchor_text"]), str(row["candidate_text"])],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            score = float(cosine_similarity([emb[0]], [emb[1]])[0][0])
            y_pred.append(1 if score >= THRESHOLD else 0)

        self.cached_accuracy = accuracy_score(y_true, y_pred) * 100.0
        return self.cached_accuracy

    def show_accuracy(self):
        try:
            acc = self.calculate_accuracy()
            messagebox.showinfo(
                "Model Accuracy", f"Fine-tuned model accuracy (test split): {acc:.2f}%"
            )
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to calculate accuracy:\n{exc}")


def main():
    root = tk.Tk()
    app = ProjectSimilarityApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
