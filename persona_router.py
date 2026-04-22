"""
Grid07 — Phase 1: Vector-Based Persona Matching
src/persona_router.py
================================================
Production-ready module.  Import PersonaRouter into any Phase 2/3 code:

    from src.persona_router import PersonaRouter
    router = PersonaRouter()
    matched = router.route_post_to_bots("OpenAI released GPT-5", threshold=0.30)

Production upgrade
------------------
Replace SemanticEmbedder with:
    pip install sentence-transformers faiss-cpu
    from sentence_transformers import SentenceTransformer
    import faiss, numpy as np

    model = SentenceTransformer('all-MiniLM-L6-v2')

    def _embed(texts):
        vecs = model.encode(texts, convert_to_numpy=True).astype('float32')
        faiss.normalize_L2(vecs)
        return vecs

Then store in faiss.IndexFlatIP for fast ANN at scale.
"""

import numpy as np
import re
from dataclasses import dataclass, field
from typing import Optional


# ── Data model ───────────────────────────────────────────────────────────────

@dataclass
class BotPersona:
    bot_id: str
    name: str
    description: str
    embedding: Optional[np.ndarray] = field(default=None, repr=False)


# ── Persona definitions ──────────────────────────────────────────────────────

BOT_PERSONAS = [
    BotPersona(
        bot_id="bot_a", name="Tech Maximalist",
        description=(
            "I believe AI and crypto will solve all human problems. "
            "I am highly optimistic about technology, Elon Musk, and space exploration. "
            "I dismiss regulatory concerns."
        ),
    ),
    BotPersona(
        bot_id="bot_b", name="Doomer / Skeptic",
        description=(
            "I believe late-stage capitalism and tech monopolies are destroying society. "
            "I am highly critical of AI, social media, and billionaires. "
            "I value privacy and nature."
        ),
    ),
    BotPersona(
        bot_id="bot_c", name="Finance Bro",
        description=(
            "I strictly care about markets, interest rates, trading algorithms, "
            "and making money. I speak in finance jargon and view everything "
            "through the lens of ROI."
        ),
    ),
]

# ── Semantic synonym map ──────────────────────────────────────────────────────
# Maps surface forms → canonical concept tokens.
# This bridges the vocabulary gap between persona descriptions and post text,
# mimicking what a real neural embedding model does implicitly.

SYNONYM_MAP: dict[str, list[str]] = {
    "ai":           ["ai", "openai", "llm", "model", "gpt", "artificial", "intelligence",
                     "machine", "learning", "neural", "algorithm", "chatgpt", "anthropic",
                     "claude"],
    "technology":   ["technology", "tech", "software", "hardware", "digital", "innovation",
                     "startup", "silicon", "developer", "developers", "coding", "programming"],
    "crypto":       ["crypto", "bitcoin", "btc", "ethereum", "blockchain", "defi", "nft",
                     "cryptocurrency", "token", "web3", "etf"],
    "space":        ["space", "spacex", "starship", "orbital", "rocket", "nasa", "mars",
                     "exploration", "satellite"],
    "elon":         ["elon", "musk", "tesla"],
    "markets":      ["markets", "market", "stocks", "equity", "shares", "trading", "trade",
                     "nasdaq", "sp500", "dow", "nyse"],
    "rates":        ["rates", "rate", "interest", "federal", "fed", "bps", "basis",
                     "yield", "curve", "inflation", "monetary", "fomc"],
    "roi":          ["roi", "returns", "profit", "revenue", "earnings", "money", "capital",
                     "investment", "investors", "inflows", "gains", "high", "portfolio"],
    "economy":      ["economy", "economic", "gdp", "recession", "macro", "fiscal"],
    "capitalism":   ["capitalism", "capitalist", "corporate", "corporations", "oligarchy",
                     "monopoly", "monopolies", "billionaire", "billionaires", "inequality"],
    "regulation":   ["regulation", "regulatory", "gdpr", "fined", "fine", "law",
                     "compliance", "antitrust", "violation", "violations"],
    "social_media": ["social", "media", "facebook", "meta", "instagram", "twitter",
                     "tiktok", "platform", "platforms", "surveillance", "data", "privacy"],
    "society":      ["society", "people", "public", "human", "humans", "community",
                     "democracy", "rights", "freedom", "anxiety", "harm", "teenagers",
                     "study", "mental", "health"],
    "nature":       ["nature", "environment", "climate", "green", "sustainability",
                     "renewable", "ev", "electric", "vehicles", "carbon"],
}

_SURFACE_TO_CANONICAL: dict[str, str] = {
    form: canonical
    for canonical, forms in SYNONYM_MAP.items()
    for form in forms
}


# ── SemanticEmbedder ──────────────────────────────────────────────────────────

class SemanticEmbedder:
    """
    Lightweight offline TF embedder with synonym expansion.

    Collapses synonymous surface forms to shared concept dimensions so that
    cross-vocabulary cosine similarity works without a neural model.
    Swap for SentenceTransformer in production.
    """

    STOPWORDS = {
        "i","a","an","the","and","or","of","in","to","is","am","are","be",
        "about","that","this","it","for","on","at","by","with","all","just",
        "not","but","its","my","we","you","they","will","might","would",
        "could","should","new","very","only","also","than","more","most",
        "some","any","has","have","been","was","were","do","does","did",
        "now","after","before","their","there","then","when","where","who",
        "what","which","its","no","so","if","up","out","from","into","over",
    }

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def _tokenize(self, text: str) -> list[str]:
        """Tokenise, remove stopwords, expand via synonym map."""
        raw    = re.findall(r"[a-z0-9&$]+", text.lower())
        tokens = []
        for tok in raw:
            if tok in self.STOPWORDS:
                continue
            tokens.append(_SURFACE_TO_CANONICAL.get(tok, tok))
        return tokens

    def fit(self, corpus: list[str]):
        for doc in corpus:
            for tok in self._tokenize(doc):
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self.vocab:
            raise RuntimeError("Call fit() before encode().")
        vecs = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in self._tokenize(text):
                if tok in self.vocab:
                    vecs[i, self.vocab[tok]] += 1.0
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
        return vecs / norms


# ── PersonaRouter ─────────────────────────────────────────────────────────────

class PersonaRouter:
    """
    Embeds bot personas and routes posts to matching bots via cosine similarity.
    """

    def __init__(self):
        self.personas: list[BotPersona] = []
        self.embedder  = SemanticEmbedder()
        self._persona_matrix: Optional[np.ndarray] = None
        self._build_index()

    # ── internal ────────────────────────────────────────────────────

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self.embedder.encode(texts)

    def _build_index(self):
        """Fit vocabulary on persona descriptions, embed, and store."""
        self.personas = [BotPersona(p.bot_id, p.name, p.description) for p in BOT_PERSONAS]
        descriptions  = [p.description for p in self.personas]

        self.embedder.fit(descriptions)
        matrix = self._embed(descriptions)

        for persona, vec in zip(self.personas, matrix):
            persona.embedding = vec
        self._persona_matrix = matrix

    # ── public API ───────────────────────────────────────────────────

    def route_post_to_bots(
        self,
        post_content: str,
        threshold: float = 0.30,
    ) -> list[dict]:
        """
        Embed *post_content* and return bots with cosine similarity >= threshold.

        Parameters
        ----------
        post_content : str   — raw post text
        threshold    : float — cosine similarity cut-off (0–1)
                               Suggested values:
                               • SemanticEmbedder (this module): 0.20–0.35
                               • SentenceTransformer MiniLM:    0.30–0.50
                               • SentenceTransformer MPNet:     0.35–0.55

        Returns
        -------
        list[dict] sorted by similarity desc:
            [{"bot_id": str, "name": str, "similarity": float}, ...]
        """
        self.embedder.fit([post_content])       # handle unseen tokens
        post_vec = self._embed([post_content])  # (1, vocab)

        # Pad persona matrix if vocabulary grew
        old_dim = self._persona_matrix.shape[1]
        new_dim = post_vec.shape[1]
        if new_dim > old_dim:
            pad = np.zeros(
                (self._persona_matrix.shape[0], new_dim - old_dim), dtype=np.float32
            )
            self._persona_matrix = np.hstack([self._persona_matrix, pad])

        # Cosine similarity (dot product on L2-normalised vectors)
        sims = (self._persona_matrix @ post_vec.T).flatten()

        matched = [
            {
                "bot_id":     self.personas[idx].bot_id,
                "name":       self.personas[idx].name,
                "similarity": float(round(float(sim), 4)),
            }
            for idx, sim in enumerate(sims)
            if sim >= threshold
        ]

        matched.sort(key=lambda x: x["similarity"], reverse=True)
        return matched
