import os
import re
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_PATH = "model/fine_tuned_model_v5"
EMBEDDINGS_PATH = "model/finetuned_embeddings_v5.npy"
DATA_PATH = "data/processed_projects.pkl"

TOP_K_RETRIEVAL = 15
TOP_K_FINAL = 5
MIN_SEMANTIC_SCORE = 0.30


def safe_text(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return text


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", safe_text(text)).strip()


def build_query_text(
    title: str,
    problem: str,
    solution: str,
    functions: str,
    objectives: str,
    tags: str,
    technologies_used: str,
) -> str:
    parts = [
        f"Title: {normalize_whitespace(title)}",
        f"Problem: {normalize_whitespace(problem)}",
        f"Solution: {normalize_whitespace(solution)}",
        f"Functions: {normalize_whitespace(functions)}",
        f"Objectives: {normalize_whitespace(objectives)}",
        f"Tags: {normalize_whitespace(tags)}",
        f"Technologies: {normalize_whitespace(technologies_used)}",
    ]
    return " | ".join(parts)


def split_csv_tokens(value: str):
    text = safe_text(value)
    if not text:
        return []
    raw = re.split(r"[,;|/]", text)
    return [normalize_whitespace(x).lower() for x in raw if normalize_whitespace(x)]


def as_token_set(value: str):
    return set(split_csv_tokens(value))


def simple_word_set(value: str):
    text = normalize_whitespace(value).lower()
    if not text:
        return set()
    return set(re.findall(r"[a-z0-9\-\+\.]+", text))


def overlap_ratio(a, b) -> float:
    set_a = set(a)
    set_b = set(b)
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union else 0.0



def explain_match(query_row, candidate_row, semantic_score: float) -> str:
     function_overlap = overlap_ratio(
        simple_word_set(query_row.get("functions", "")),
        simple_word_set(candidate_row.get("functions", "")),
    )

     objective_overlap = overlap_ratio(
        simple_word_set(query_row.get("objectives", "")),
        simple_word_set(candidate_row.get("objectives", "")),
    )

     if semantic_score >= 0.80:
        return "very similar project idea"
     elif semantic_score >= 0.65:
        if function_overlap >= 0.20 or objective_overlap >= 0.20:
            return "similar idea with related functions/objectives"
        return "moderately similar idea"
     else:
        return "limited semantic similarity"
   


@dataclass
class SearchResult:
    project_id: str
    title: str
    domain: str
    semantic_score: float
    final_score: float
    verdict: str
    explanation: str


class ProjectSimilarityEngine:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
        if not os.path.exists(EMBEDDINGS_PATH):
            raise FileNotFoundError(f"Embeddings not found: {EMBEDDINGS_PATH}")
        if not os.path.exists(DATA_PATH):
            raise FileNotFoundError(f"Processed projects not found: {DATA_PATH}")

        self.model = SentenceTransformer(MODEL_PATH)
        self.embeddings = np.load(EMBEDDINGS_PATH)
        self.df = pd.read_pickle(DATA_PATH).reset_index(drop=True)

        if len(self.df) != len(self.embeddings):
            raise ValueError("Dataframe row count does not match embeddings count.")

        print("Similarity engine loaded.")
        print(f"Projects: {len(self.df)}")
        print(f"Domains: {self.df['domain'].value_counts().to_dict()}")

    @staticmethod
    def _rerank_score(query_row: Dict, candidate_row: pd.Series, semantic_score: float) -> float:
        tag_score = overlap_ratio(
            as_token_set(query_row["tags"]),
            as_token_set(candidate_row["tags"]),
        )
        tech_score = overlap_ratio(
            as_token_set(query_row["technologies_used"]),
            as_token_set(candidate_row["technologies_used"]),
        )
        function_score = overlap_ratio(
            simple_word_set(query_row["functions"]),
            simple_word_set(candidate_row["functions"]),
        )
        objective_score = overlap_ratio(
            simple_word_set(query_row["objectives"]),
            simple_word_set(candidate_row["objectives"]),
        )

        if semantic_score >= 0.60:
          final_score = (
              0.75 * semantic_score
            + 0.15 * function_score
            + 0.10 * objective_score
         )
        else:
         final_score = semantic_score
        return float(final_score)
    
      
    @staticmethod
    
    def _verdict(score: float) -> str:
        if score >= 0.85:
            return "Very High Similarity"
        if score >= 0.70:
            return "High Similarity"
        if score >= 0.55:
            return "Moderate Similarity"
        return "Low Similarity"

    def search(
        self,
        title: str,
        problem: str,
        solution: str,
        functions: str,
        objectives: str,
        tags: str,
        technologies_used: str,
        department: str,
        top_k_retrieval: int = TOP_K_RETRIEVAL,
        top_k_final: int = TOP_K_FINAL,
    ) -> List[SearchResult]:

        if not safe_text(department):
            raise ValueError("Department must not be empty.")

        if not any([safe_text(title), safe_text(problem), safe_text(solution)]):
            raise ValueError("At least title, problem, or solution must contain content.")

        query_row = {
            "title": title,
            "problem": problem,
            "solution": solution,
            "functions": functions,
            "objectives": objectives,
            "tags": tags,
            "technologies_used": technologies_used,
        }

        query_text = build_query_text(**query_row)

        query_vec = self.model.encode(
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        dept_mask = self.df["domain"].astype(str).str.strip() == str(department).strip()
        dept_indices = self.df[dept_mask].index.tolist()

        if not dept_indices:
            print(f"No projects found in department: {department}")
            return []

        dept_embeddings = self.embeddings[dept_indices]
        semantic_scores = cosine_similarity(query_vec, dept_embeddings)[0]

        retrieval_order = semantic_scores.argsort()[-top_k_retrieval:][::-1]

        ranked_results = []
        for rel_idx in retrieval_order:
            original_idx = dept_indices[rel_idx]
            candidate = self.df.iloc[original_idx]
            sem_score = float(semantic_scores[rel_idx])

            if sem_score < MIN_SEMANTIC_SCORE:
                continue

            final_score = self._rerank_score(query_row, candidate, sem_score)
            explanation = explain_match(query_row, candidate, sem_score)

            ranked_results.append(
                SearchResult(
                    project_id=str(candidate["project_id"]),
                    title=str(candidate["title"]),
                    domain=str(candidate["domain"]),
                    semantic_score=sem_score,
                    final_score=final_score,
                    verdict=self._verdict(final_score),
                    explanation=explanation,
                )
            )

        ranked_results.sort(key=lambda x: x.final_score, reverse=True)
        return ranked_results[:top_k_final]


def print_results(results: List[SearchResult]):
    if not results:
        print("No results.")
        return

    print("\nTop similar projects")
    print("=" * 80)
    for i, r in enumerate(results, start=1):
        print(f"{i}. {r.title}")
        print(f"   Project ID      : {r.project_id}")
        print(f"   Department      : {r.domain}")
        print(f"   Semantic Score  : {r.semantic_score:.4f}")
        print(f"   Final Score     : {r.final_score:.4f}")
        print(f"   Verdict         : {r.verdict}")
        print(f"   Why matched     : {r.explanation}")
        print("-" * 80)


if __name__ == "__main__":
    engine = ProjectSimilarityEngine()

    results = engine.search(
        title="Smart Clinic System",
        problem="Manual clinic queue handling causes delays and poor patient flow.",
        solution="A web application that manages appointments, doctor queues, and notifications.",
        functions="booking, queue management, notifications, patient registration",
        objectives="reduce waiting time, improve clinic workflow, organize appointments",
        tags="health, web, clinic, queue",
        technologies_used="python, django, postgresql",
        department="Programming",
    )

    print_results(results)