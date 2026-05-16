"""
CatalogRetriever
Hybrid retrieval: TF-IDF cosine similarity + keyword/field boosting.
No external vector DB required — keeps cold-start fast and dependencies light.
"""

import math
import re
from collections import defaultdict
from typing import Any


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class CatalogRetriever:
    """
    Lightweight TF-IDF retriever over the SHL catalog.

    Scores each document against a query using:
      score = tfidf_cosine_sim(query, doc) * field_boost
    
    Field boosts:
      - Exact name match: 3×
      - Keyword hits: 1.5× per keyword
      - test_type match: 1.4×
      - job_level match: 1.3×
    """

    TEST_TYPE_LABELS = {
        "A": "Ability & Aptitude",
        "B": "Behavioural (Situational)",
        "K": "Knowledge & Skills",
        "P": "Personality & Behaviour",
        "S": "Simulation",
        "C": "Competency-based Interview",
    }

    def __init__(self, catalog: list[dict[str, Any]]):
        self.catalog = catalog
        self._build_index()

    # ── Index construction ────────────────────────────────────────────────────

    def _build_index(self):
        """Build TF-IDF index over name + description + keywords."""
        N = len(self.catalog)
        self._doc_tokens: list[list[str]] = []
        df: dict[str, int] = defaultdict(int)

        for doc in self.catalog:
            tokens = _tokenize(
                f"{doc['name']} {doc['description']} {' '.join(doc.get('keywords', []))}"
            )
            self._doc_tokens.append(tokens)
            for t in set(tokens):
                df[t] += 1

        self._idf: dict[str, float] = {
            t: math.log((N + 1) / (cnt + 1)) + 1 for t, cnt in df.items()
        }

        self._doc_vecs: list[dict[str, float]] = []
        for tokens in self._doc_tokens:
            tf: dict[str, float] = defaultdict(float)
            for t in tokens:
                tf[t] += 1
            total = len(tokens) or 1
            vec = {t: (cnt / total) * self._idf.get(t, 1) for t, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1
            self._doc_vecs.append({t: v / norm for t, v in vec.items()})

    # ── Query ─────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: dict | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return top_k assessments sorted by relevance.

        filters (optional):
          test_types: list[str]  e.g. ["A", "P"]
          job_levels: list[str]  e.g. ["Graduate", "Manager"]
          remote_only: bool
        """
        q_tokens = _tokenize(query)
        tf: dict[str, float] = defaultdict(float)
        for t in q_tokens:
            tf[t] += 1
        total = len(q_tokens) or 1
        q_vec = {t: (cnt / total) * self._idf.get(t, 1) for t, cnt in tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1
        q_vec = {t: v / q_norm for t, v in q_vec.items()}

        scored: list[tuple[float, dict]] = []

        for i, doc in enumerate(self.catalog):
            # Filter stage
            if filters:
                if filters.get("test_types"):
                    if not any(
                        tt in doc.get("test_types", [])
                        for tt in filters["test_types"]
                    ):
                        continue
                if filters.get("job_levels"):
                    if not any(
                        jl in doc.get("job_levels", [])
                        for jl in filters["job_levels"]
                    ):
                        continue
                if filters.get("remote_only") and not doc.get("remote_testing"):
                    continue

            # TF-IDF cosine similarity
            sim = sum(q_vec.get(t, 0) * v for t, v in self._doc_vecs[i].items())

            # Field boosts
            boost = 1.0
            name_tokens = set(_tokenize(doc["name"]))
            q_set = set(q_tokens)
            if q_set & name_tokens:
                overlap = len(q_set & name_tokens) / max(len(name_tokens), 1)
                boost *= 1 + 2 * overlap  # up to 3×

            for kw in doc.get("keywords", []):
                if kw.lower() in query.lower():
                    boost *= 1.15

            if filters and filters.get("test_types"):
                if any(tt in doc.get("test_types", []) for tt in filters["test_types"]):
                    boost *= 1.4

            if filters and filters.get("job_levels"):
                if any(jl in doc.get("job_levels", []) for jl in filters["job_levels"]):
                    boost *= 1.3

            scored.append((sim * boost, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    def get_by_name(self, name: str) -> dict | None:
        """Exact or partial name lookup."""
        name_lower = name.lower()
        for doc in self.catalog:
            if doc["name"].lower() == name_lower:
                return doc
        for doc in self.catalog:
            if name_lower in doc["name"].lower():
                return doc
        return None

    def get_all_names(self) -> list[str]:
        return [doc["name"] for doc in self.catalog]

    def format_for_context(self, docs: list[dict]) -> str:
        """Format docs as a concise catalog block for prompt injection."""
        lines = []
        for d in docs:
            types = ", ".join(
                f"{t} ({self.TEST_TYPE_LABELS.get(t, t)})" for t in d.get("test_types", [])
            )
            levels = ", ".join(d.get("job_levels", []))
            lines.append(
                f"- **{d['name']}** | Types: {types} | Levels: {levels} | "
                f"Duration: {d.get('duration_minutes', '?')} min | URL: {d['url']}\n"
                f"  {d['description']}"
            )
        return "\n".join(lines)

    def catalog_summary(self) -> str:
        """One-line summary of catalog for system prompt."""
        return (
            f"The SHL catalog contains {len(self.catalog)} Individual Test Solutions. "
            f"Test types: A=Ability/Aptitude, B=Behavioural, K=Knowledge/Skills, "
            f"P=Personality, S=Simulation, C=Interview."
        )
