import re
from dataclasses import dataclass
from typing import Any

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

COLLECTION_NAME = "scriptures"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
QDRANT_URL = "http://localhost:6333"


@dataclass
class SearchResult:
    reference: str
    text: str
    semantic_score: float
    lexical_score: float
    final_score: float
    payload: dict[str, Any]


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "been", "before",
    "behold", "but", "by", "came", "come", "did", "do", "does", "for", "from",
    "had", "has", "have", "he", "her", "him", "his", "i", "if", "in", "into",
    "is", "it", "its", "let", "man", "men", "my", "not", "now", "of", "on",
    "or", "our", "said", "say", "shall", "she", "so", "that", "the", "thee",
    "their", "them", "then", "there", "therefore", "these", "they", "this",
    "thou", "thy", "to", "unto", "upon", "us", "was", "were", "when", "which",
    "who", "will", "with", "ye", "you", "your",
}


def clean_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\u00a0", " ")
    text = text.replace("\ufffd", "")
    text = text.replace("?", "")

    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_text(text: str) -> str:
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def stem(token: str) -> str:
    """
    Stemmer simple y genérico para lenguaje bíblico.
    """
    irregular = {
        "hath": "have",
        "doth": "do",
        "saith": "say",
        "maketh": "make",
        "giveth": "give",
        "taketh": "take",
        "cometh": "come",
        "goeth": "go",
        "ceaseth": "cease",
        "speaketh": "speak",
        "believeth": "believe",
        "repenteth": "repent",
        "sought": "seek",
        "brought": "bring",
        "taught": "teach",
        "fought": "fight",
    }

    if token in irregular:
        return irregular[token]

    suffixes = [
        ("eth", ""),
        ("est", ""),
        ("ies", "y"),
        ("ing", ""),
        ("ed", ""),
        ("es", ""),
        ("s", ""),
    ]

    for suffix, replacement in suffixes:
        if token.endswith(suffix) and len(token) > len(suffix) + 3:
            return token[: -len(suffix)] + replacement

    return token


def tokenize(text: str) -> list[str]:
    tokens = []

    for token in normalize_text(text).split():
        token = stem(token)

        if len(token) < 3:
            continue

        if token in STOPWORDS:
            continue

        tokens.append(token)

    return tokens


def keyword_terms(query: str, max_terms: int = 8) -> list[str]:
    """
    Extrae términos importantes automáticamente desde la query.
    """
    seen = set()
    terms = []

    for token in tokenize(query):
        if token not in seen:
            terms.append(token)
            seen.add(token)

        if len(terms) >= max_terms:
            break

    return terms


def lexical_score(query: str, candidate: str) -> float:
    """
    Score textual mejorado priorizando la cobertura de palabras clave.
    """
    query_norm = normalize_text(query)
    candidate_norm = normalize_text(candidate)

    query_tokens = keyword_terms(query, max_terms=12)
    candidate_tokens = tokenize(candidate)

    if not query_tokens or not candidate_tokens:
        return 0.0

    query_set = set(query_tokens)
    candidate_set = set(candidate_tokens)

    overlap = query_set.intersection(candidate_set)
    coverage = len(overlap) / len(query_set)

    score = 0.0

    # 1. Cobertura de palabras importantes (peso aumentado)
    score += coverage * 0.60

    # 2. Coincidencia exacta de la query dentro del candidato (peso ajustado)
    if query_norm and query_norm in candidate_norm:
        score += 0.40

    # 3. Coincidencia de pares consecutivos (bigramas)
    query_bigrams = set(zip(query_tokens, query_tokens[1:]))
    candidate_bigrams = set(zip(candidate_tokens, candidate_tokens[1:]))

    bigram_overlap = query_bigrams.intersection(candidate_bigrams)

    if bigram_overlap:
        score += min(0.20, 0.08 * len(bigram_overlap))

    return min(score, 1.0)


def semantic_search(
        client: QdrantClient,
        model: SentenceTransformer,
        query: str,
        candidate_limit: int,
) -> list[tuple[dict[str, Any], float]]:
    query_vector = model.encode(
        query,
        normalize_embeddings=True,
    ).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=candidate_limit,
        with_payload=True,
    )

    return [(hit.payload, hit.score) for hit in results.points]


def lexical_scan(
        client: QdrantClient,
        query: str,
        min_overlap: int = 2,
        page_size: int = 512,
) -> list[tuple[dict[str, Any], float]]:
    query_terms = set(keyword_terms(query, max_terms=12))

    if not query_terms:
        return []

    results = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=page_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload
            candidate_text = payload.get("clean_text") or payload.get("text") or ""

            candidate_terms = set(tokenize(candidate_text))
            overlap = query_terms.intersection(candidate_terms)

            if len(overlap) >= min_overlap:
                score = lexical_score(query, candidate_text)

                if score > 0:
                    results.append((payload, score))

        if offset is None:
            break

    return results


def combine_results(
        semantic_results: list[tuple[dict[str, Any], float]],
        lexical_results: list[tuple[dict[str, Any], float]],
        query: str,
) -> list[SearchResult]:
    combined: dict[str, SearchResult] = {}

    # 1. Procesar resultados semánticos (Búsqueda Híbrida Aditiva)
    for payload, semantic in semantic_results:
        reference = payload["reference"]
        candidate_text = payload.get("clean_text") or payload.get("text") or ""

        lex = lexical_score(query, candidate_text)

        # Penalización: Si el modelo semántico trae algo sin palabras clave, castígalo.
        if lex == 0.0:
            semantic_adjusted = semantic * 0.70
        else:
            semantic_adjusted = semantic

        # Alpha Blending: Combinación ponderada
        final = (semantic_adjusted * 0.60) + (lex * 0.40)

        combined[reference] = SearchResult(
            reference=reference,
            text=payload["text"],
            semantic_score=semantic,
            lexical_score=lex,
            final_score=final,
            payload=payload,
        )

    # 2. Procesar resultados léxicos puros
    for payload, lex in lexical_results:
        reference = payload["reference"]

        if reference in combined:
            existing = combined[reference]
            existing.lexical_score = max(existing.lexical_score, lex)

            # Recalculamos el final score
            sem_adj = existing.semantic_score * 0.70 if existing.lexical_score == 0.0 else existing.semantic_score
            existing.final_score = (sem_adj * 0.60) + (existing.lexical_score * 0.40)
        else:

            final_boosted = min(lex * 1.5, 1.0)
            combined[reference] = SearchResult(
                reference=reference,
                text=payload["text"],
                semantic_score=0.0,
                lexical_score=lex,
                final_score=final_boosted,
                payload=payload,
            )

    return sorted(
        combined.values(),
        key=lambda item: item.final_score,
        reverse=True,
    )


def search(
        query: str,
        limit: int = 20,
        candidate_limit: int = 500,  # Aumentado para mayor cobertura semántica
):
    model = SentenceTransformer(MODEL_NAME)
    client = QdrantClient(url=QDRANT_URL)

    semantic_results = semantic_search(
        client=client,
        model=model,
        query=query,
        candidate_limit=candidate_limit,
    )

    lexical_results = lexical_scan(
        client=client,
        query=query,
        min_overlap=2,  # Solo escanea versículos con al menos 2 palabras clave
        page_size=512,
    )

    ranked = combine_results(
        semantic_results=semantic_results,
        lexical_results=lexical_results,
        query=query,
    )

    print(f"Query: {query}")
    print(f"Extracted terms: {keyword_terms(query)}")
    print()

    for item in ranked[:limit]:
        print("-" * 80)
        print(f"Final score: {item.final_score:.4f}")
        print(f"Semantic score: {item.semantic_score:.4f}")
        print(f"Lexical score: {item.lexical_score:.4f}")
        print(f"Reference: {item.reference}")
        print(item.text)


if __name__ == "__main__":
    search(
        "For behold, the Spirit of the Lord ceaseth soon to strive with them",
        limit=20,
        candidate_limit=500,
    )