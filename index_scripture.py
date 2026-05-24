import json
import re
import hashlib
from pathlib import Path
from typing import Any

from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)

SCRIPTURES_FILE = Path("scriptures.json")
COLLECTION_NAME = "scriptures"

# MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
QDRANT_URL = "http://localhost:6333"


def clean_scripture_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\u00a0", " ")
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\[.*?]", "", text)
    text = re.sub(r"\s+[a-z]\s+", " ", text)

    return text.strip()


def normalize_for_embedding(book: str, chapter: int, verse: str, text: str) -> str:
    clean_text = clean_scripture_text(text)

    return f"{book} {chapter}:{verse}. {clean_text}"


def make_stable_id(book: str, chapter: int, verse: str) -> int:
    raw = f"{book}:{chapter}:{verse}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    return int(digest[:16], 16)


def load_scriptures(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    cleaned = []

    for item in data:
        book = item["book"]
        chapter = int(item["chapter"])
        verse = str(item["verse"])
        original_text = item["text"]
        cleaned_text = clean_scripture_text(original_text)

        if not cleaned_text:
            continue

        cleaned.append(
            {
                "id": make_stable_id(book, chapter, verse),
                "book": book,
                "chapter": chapter,
                "verse": verse,
                "reference": f"{book} {chapter}:{verse}",
                "text": original_text,
                "clean_text": cleaned_text,
                "embedding_text": normalize_for_embedding(
                    book=book,
                    chapter=chapter,
                    verse=verse,
                    text=original_text,
                ),
            }
        )

    return cleaned


def recreate_collection(client: QdrantClient, vector_size: int) -> None:

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )


def batch_iter(items: list[Any], batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i: i + batch_size]


def main() -> None:
    scriptures = load_scriptures(SCRIPTURES_FILE)

    print(f"Loaded {len(scriptures)} verses")

    model = SentenceTransformer(MODEL_NAME)
    vector_size = model.get_embedding_dimension()

    client = QdrantClient(url=QDRANT_URL)

    if vector_size:
        recreate_collection(client, vector_size)
    else:
        recreate_collection(client, 768)

    batch_size = 128

    for batch in tqdm(list(batch_iter(scriptures, batch_size)), desc="Indexing"):
        texts = [item["embedding_text"] for item in batch]

        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        points = []

        for item, vector in zip(batch, vectors):
            points.append(
                PointStruct(
                    id=item["id"],
                    vector=vector.tolist(),
                    payload={
                        "book": item["book"],
                        "chapter": item["chapter"],
                        "verse": item["verse"],
                        "reference": item["reference"],
                        "text": item["text"],
                        "clean_text": item["clean_text"],
                    },
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
        )

    print("Done indexing scriptures.")


if __name__ == "__main__":
    main()
