import re
from contextlib import asynccontextmanager
from typing import Any, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

COLLECTION_NAME = "scriptures"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
QDRANT_URL = "http://localhost:6333"

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading model...")
    ml_models["encoder"] = SentenceTransformer(MODEL_NAME)
    ml_models["qdrant"] = QdrantClient(url=QDRANT_URL)
    print("Model loaded.")
    yield
    ml_models.clear()


app = FastAPI(title="Scripture RAG API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str
    limit: int = 15


class SearchResultItem(BaseModel):
    reference: str
    text: str
    final_score: float
    semantic_score: float
    lexical_score: float
    matched_query: str | None = None
    query_type: str | None = None


class CrossReferenceResponse(BaseModel):
    source_reference: str
    source_text: str
    references: List[SearchResultItem]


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
    leading_stops = r"^(and|but|for|therefore|wherefore|behold|now|then|so|yea)\s+"

    for part in parts:
        part = part.strip()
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


@app.post("/api/search", response_model=List[SearchResultItem])
def api_search(req: SearchRequest):
    model = ml_models["encoder"]
    client = ml_models["qdrant"]

    query_vector = model.encode(req.query, normalize_embeddings=True).tolist()


    sem_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=500,
        with_payload=True
    )

    combined = {}


    for hit in sem_results.points:
        ref = hit.payload["reference"]
        candidate_text = hit.payload.get("clean_text") or hit.payload.get("text") or ""
        lex = lexical_score(req.query, candidate_text)

        sem_adj = hit.score * 0.70 if lex == 0.0 else hit.score
        final = (sem_adj * 0.60) + (lex * 0.40)

        combined[ref] = {
            "reference": ref,
            "text": hit.payload["text"],
            "semantic_score": hit.score,
            "lexical_score": lex,
            "final_score": final
        }


    query_terms = set(keyword_terms(req.query, max_terms=12))
    if query_terms:
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=512,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload
                ref = payload["reference"]
                candidate_text = payload.get("clean_text") or payload.get("text") or ""
                candidate_terms = set(tokenize(candidate_text))
                overlap = query_terms.intersection(candidate_terms)

                if len(overlap) >= 2:
                    lex = lexical_score(req.query, candidate_text)
                    if lex > 0:
                        if ref in combined:
                            existing = combined[ref]
                            existing["lexical_score"] = max(existing["lexical_score"], lex)
                            sem_adj = existing["semantic_score"] * 0.70 if existing["lexical_score"] == 0.0 else \
                                existing["semantic_score"]
                            existing["final_score"] = (sem_adj * 0.60) + (existing["lexical_score"] * 0.40)
                        else:
                            combined[ref] = {
                                "reference": ref,
                                "text": payload["text"],
                                "semantic_score": 0.0,
                                "lexical_score": lex,
                                "final_score": min(lex * 1.5, 1.0)
                            }
            if offset is None:
                break

    results_list = list(combined.values())
    results_list.sort(key=lambda x: x["final_score"], reverse=True)
    return results_list[:req.limit]


@app.get("/api/cross-references/{book}/{chapter}/{verse}", response_model=CrossReferenceResponse)
def api_cross_references(book: str, chapter: int, verse: str, limit: int = 15):
    model = ml_models["encoder"]
    client = ml_models["qdrant"]

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(must=[
            FieldCondition(key="book", match=MatchValue(value=book)),
            FieldCondition(key="chapter", match=MatchValue(value=chapter)),
            FieldCondition(key="verse", match=MatchValue(value=str(verse))),
        ]),
        limit=1,
        with_payload=True
    )

    if not points:
        raise HTTPException(status_code=404, detail="Versículo no encontrado")

    source_payload = points[0].payload
    source_text = source_payload.get("clean_text") or source_payload.get("text")
    queries = make_queries(source_text)
    grouped = {}

    for query_type, query in queries:
        query_vector = model.encode(query, normalize_embeddings=True).tolist()
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=50,
            with_payload=True
        )

        for hit in results.points:
            ref = hit.payload["reference"]
            if is_same_reference(hit.payload, book, chapter, str(verse)):
                continue

            candidate_text = hit.payload.get("clean_text") or hit.payload.get("text") or ""
            lex_score = lexical_score(query, candidate_text)

            sem_adj = hit.score * 0.70 if lex_score == 0.0 else hit.score
            final_score = (sem_adj * 0.60) + (lex_score * 0.40)

            if ref not in grouped or final_score > grouped[ref]["final_score"]:
                grouped[ref] = {
                    "reference": ref,
                    "text": hit.payload["text"],
                    "semantic_score": hit.score,
                    "lexical_score": lex_score,
                    "final_score": final_score,
                    "matched_query": query,
                    "query_type": query_type
                }

    ranked = sorted(grouped.values(), key=lambda x: x["final_score"], reverse=True)

    return {
        "source_reference": source_payload["reference"],
        "source_text": source_text,
        "references": ranked[:limit]
    }


def is_same_reference(payload: dict[str, Any], book: str, chapter: int, verse: str) -> bool:
    return (
            payload.get("book") == book
            and int(payload.get("chapter")) == int(chapter)
            and str(payload.get("verse")) == str(verse)
    )
