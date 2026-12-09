"""把已经算好的向量迁进一个新的 Qdrant 集合，不再调用 embedding 接口。"""

import argparse
import os
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from pipeline import Snapshot, load_snapshot


def migrate(
    snapshot: Snapshot, client: QdrantClient, collection: str, server: bool = False
) -> list[str]:
    """新建一个空集合，并把原快照里的向量和正文写进去。

    向量保持原来的数值。每条记录的 payload 带上正文、元数据和当时的 embedding 配置。集合名必须是新的，避免把旧片段留在新快照里。

    Args:
        snapshot (pipeline.Snapshot): 已经加载的 FAISS 快照。向量矩阵形状是 ``(N, D)``。
            ``N`` 是文档条数，``D`` 是向量维度。dtype: float32。
        client (qdrant_client.QdrantClient): 连到本地目录或 Qdrant 服务的客户端。
        collection (str): 新集合的名字。这个名字还不能存在。
        server (bool): 为真时，给 ``metadata.kind`` 和 ``metadata.source_id`` 建关键词索引，方便服务端过滤。

    Returns:
        list[str]: 写入的点 ID，顺序与快照文档一致。ID 由原来的文档 ID 稳定生成。

    Raises:
        ValueError: ``collection`` 已经存在。
    """
    if client.collection_exists(collection):
        raise ValueError("Use a fresh collection name to avoid retaining stale chunks.")
    client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(
            size=snapshot.index.d, distance=models.Distance.COSINE
        ),
    )
    if server:
        for field in ["kind", "source_id"]:
            client.create_payload_index(
                collection, "metadata." + field, models.PayloadSchemaType.KEYWORD
            )
    ids = [str(uuid5(NAMESPACE_URL, doc.id)) for doc in snapshot.documents]
    for start in range(0, len(ids), 128):
        points = [
            models.PointStruct(
                id=ids[i],
                vector=snapshot.vectors[i].tolist(),
                payload={
                    "page_content": snapshot.documents[i].page_content,
                    "metadata": snapshot.documents[i].metadata,
                    "embedding_spec": snapshot.manifest["embedding"],
                },
            )
            for i in range(start, min(start + 128, len(ids)))
        ]
        client.upsert(collection_name=collection, points=points, wait=True)
    return ids


def main() -> None:
    """把一份可信快照复制到本地 Qdrant，或复制到 ``QDRANT_URL`` 指向的服务。

    设置了 ``QDRANT_URL`` 时连接服务，并带上可选的 ``QDRANT_API_KEY``。否则把数据写到 ``--path`` 目录。
    """
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--path", type=Path, default=Path("data/qdrant"))
    args = parser.parse_args()
    url = os.getenv("QDRANT_URL")
    client = (
        QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"))
        if url
        else QdrantClient(path=str(args.path))
    )
    try:
        ids = migrate(
            load_snapshot(args.snapshot), client, args.collection, server=bool(url)
        )
        print(f"Stored {len(ids)} existing vectors; no embedding API calls.")
    finally:
        client.close()


if __name__ == "__main__":
    main()
