from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

if __name__ == '__main__':
    client = QdrantClient(url="http://localhost:6333")

    points, _ = client.scroll(
        collection_name="scriptures",
        scroll_filter=Filter(
            must=[
                FieldCondition(key="book", match=MatchValue(value="gen")),
                FieldCondition(key="chapter", match=MatchValue(value=6)),
                FieldCondition(key="verse", match=MatchValue(value="3")),
            ]
        ),
        limit=1,
        with_payload=True,
    )

    print(points[0].payload if points else "No encontrado")
