import re
from dataclasses import dataclass
from typing import Any

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

COLLECTION_NAME = "scriptures"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
QDRANT_URL = "http://localhost:6333"


@dataclass
class SearchResult:
    reference: str
    text: str
    matched_query: str
    semantic_score: float
    lexical_score: float
    final_score: float
    query_type: str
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
    irregular = {
        "hath": "have", "doth": "do", "saith": "say", "maketh": "make",
        "giveth": "give", "taketh": "take", "cometh": "come", "goeth": "go",
        "ceaseth": "cease", "speaketh": "speak", "believeth": "believe",
        "repenteth": "repent", "sought": "seek", "brought": "bring",
        "taught": "teach", "fought": "fight",
    }

    if token in irregular:
        return irregular[token]

    suffixes = [("eth", ""), ("est", ""), ("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")]
    for suffix, replacement in suffixes:
        if token.endswith(suffix) and len(token) > len(suffix) + 3:
            return token[: -len(suffix)] + replacement
    return token


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in normalize_text(text).split():
        token = stem(token)
        if len(token) >= 3 and token not in STOPWORDS:
            tokens.append(token)
    return tokens


def keyword_terms(query: str, max_terms: int = 12) -> list[str]:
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
    score += coverage * 0.60

    if query_norm and query_norm in candidate_norm:
        score += 0.40

    query_bigrams = set(zip(query_tokens, query_tokens[1:]))
    candidate_bigrams = set(zip(candidate_tokens, candidate_tokens[1:]))
    bigram_overlap = query_bigrams.intersection(candidate_bigrams)

    if bigram_overlap:
        score += min(0.20, 0.08 * len(bigram_overlap))

    return min(score, 1.0)


def split_into_clauses(text: str) -> list[str]:
    text = clean_text(text)
    parts = re.split(r"[;:.!?]", text)
    clauses = []

    # Conectores iniciales comunes en las escrituras que diluyen el sentido
    leading_stops = r"^(and|but|for|therefore|wherefore|behold|now|then|so|yea)\s+"

    for part in parts:
        part = part.strip()

        # Eliminar conectores iniciales iterativamente (ej: "And behold, ")
        while True:
            cleaned = re.sub(leading_stops, "", part, flags=re.IGNORECASE)
            if cleaned == part:
                break
            part = cleaned

        if len(part.split()) >= 6:
            clauses.append(part)

    return clauses


def make_queries(source_text: str) -> list[tuple[str, str]]:
    source_text = clean_text(source_text)
    queries = [("full_verse", source_text)]

    for clause in split_into_clauses(source_text):
        queries.append(("clause", clause))

    seen = set()
    unique_queries = []

    for query_type, query in queries:
        key = query.lower().strip()
        if key not in seen:
            unique_queries.append((query_type, query))
            seen.add(key)

    return unique_queries


def get_source_verse(client: QdrantClient, book: str, chapter: int, verse: str) -> dict[str, Any]:
    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(
            must=[
                FieldCondition(key="book", match=MatchValue(value=book)),
                FieldCondition(key="chapter", match=MatchValue(value=chapter)),
                FieldCondition(key="verse", match=MatchValue(value=str(verse))),
            ]
        ),
        limit=1,
        with_payload=True,
        with_vectors=False,
    )

    if not points:
        raise ValueError(f"No encontré {book} {chapter}:{verse}")

    return points[0].payload


def query_qdrant(client: QdrantClient, model: SentenceTransformer, query: str, limit: int):
    query_vector = model.encode(query, normalize_embeddings=True).tolist()
    return client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit,
        with_payload=True,
    )


def is_same_reference(payload: dict[str, Any], book: str, chapter: int, verse: str) -> bool:
    return (
            payload.get("book") == book
            and int(payload.get("chapter")) == int(chapter)
            and str(payload.get("verse")) == str(verse)
    )


def find_cross_references(
        client: QdrantClient,
        model: SentenceTransformer,
        book: str,
        chapter: int,
        verse: str,
        limit: int = 15,
        search_limit_per_query: int = 50,
):
    source_payload = get_source_verse(client=client, book=book, chapter=chapter, verse=str(verse))
    source_text = source_payload.get("clean_text") or source_payload.get("text") or ""
    queries = make_queries(source_text)

    grouped: dict[str, SearchResult] = {}

    for query_type, query in queries:
        results = query_qdrant(client=client, model=model, query=query, limit=search_limit_per_query)

        for hit in results.points:
            payload = hit.payload
            if is_same_reference(payload, book, chapter, str(verse)):
                continue

            reference = payload["reference"]
            candidate_text = payload.get("clean_text") or payload.get("text") or ""

            # --- ALPHA BLENDING LOGIC ---
            semantic_score = hit.score
            lex_score = lexical_score(query, candidate_text)

            # Penalización a falsos positivos semánticos
            if lex_score == 0.0:
                semantic_adjusted = semantic_score * 0.70
            else:
                semantic_adjusted = semantic_score

            # Híbrido: 60% Semántico / 40% Léxico
            final = (semantic_adjusted * 0.60) + (lex_score * 0.40)

            result = SearchResult(
                reference=reference,
                text=payload["text"],
                matched_query=query,
                semantic_score=semantic_score,
                lexical_score=lex_score,
                final_score=final,
                query_type=query_type,
                payload=payload,
            )

            # Max Pooling: Nos quedamos con la conexión más fuerte (mayor final_score)
            if reference not in grouped or final > grouped[reference].final_score:
                grouped[reference] = result

    ranked = sorted(
        grouped.values(),
        key=lambda item: item.final_score,
        reverse=True,
    )

    print_results(source_payload=source_payload, results=ranked[:limit])


def print_results(source_payload: dict[str, Any], results: list[SearchResult]) -> None:
    print("=" * 80)
    print("SOURCE")
    print("=" * 80)
    print(f"{source_payload['reference']}")
    print(source_payload["text"])
    print()

    print("=" * 80)
    print("REFERENCES")
    print("=" * 80)

    for item in results:
        print("-" * 80)
        print(f"Reference: {item.reference}")
        print(item.text)
        print()
        print(f"Final Score: {item.final_score:.4f} (Sem: {item.semantic_score:.4f} | Lex: {item.lexical_score:.4f})")
        print(f"Query type: {item.query_type}")
        print(f"Matched query: {item.matched_query}")
        print()


if __name__ == "__main__":
    # Inicialización única para mayor rendimiento
    main_model = SentenceTransformer(MODEL_NAME)
    main_client = QdrantClient(url=QDRANT_URL)

    find_cross_references(
        client=main_client,
        model=main_model,
        book="1-ne",
        chapter=7,
        verse="14",
        limit=15,
        search_limit_per_query=50,
    )