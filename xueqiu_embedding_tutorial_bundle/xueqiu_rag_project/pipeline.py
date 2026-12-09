"""清洗记录、调用 LangChain 生成文本向量，并保存可以再次读取的 FAISS 快照。

向量、正文和模型配置分开放。读取时核对维度和文件校验和，避免把不同模型的向量混进同一次检索。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import tiktoken
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CLEAN_VERSION = "nfc-finance-v1"
CHUNK_VERSION = "cl100k-700-100-title-v1"
OPENAI_BASE = "https://api.openai.com/v1"


def digest(value: str | bytes) -> str:
    """计算文本或字节的 SHA-256，当作稳定标识。

    同样的输入始终得到同样的结果，用来给文章、片段和视频命名。

    Args:
        value (str | bytes): 要计算摘要的文本或原始字节。文本按 UTF-8 编码后再计算。

    Returns:
        str: 64 个十六进制字符的 SHA-256 摘要。
    """
    return hashlib.sha256(
        value.encode() if isinstance(value, str) else value
    ).hexdigest()


def file_digest(path: Path) -> str:
    """分块计算文件的 SHA-256，避免把整个视频读进内存。

    Args:
        path (pathlib.Path): 要读取的本地文件。

    Returns:
        str: 64 个十六进制字符的 SHA-256 摘要。

    Raises:
        OSError: 文件不存在或无法读取。
    """
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def utc_now() -> str:
    """返回当前的 UTC 时间，并带上时区。

    Returns:
        str: ISO 8601 时间字符串，例如 ``2026-12-09T06:00:00+00:00``。
    """
    return datetime.now(UTC).isoformat()


def write_json(path: Path, value: Any) -> None:
    """把一个 JSON 文件整个替换掉。

    先写入同目录的临时文件，再替换目标文件，避免写到一半留下半截内容。

    Args:
        path (pathlib.Path): 要写入的 JSON 文件。父目录不存在时会创建。
        value (Any): 可以交给 ``json.dumps`` 的对象。

    Raises:
        OSError: 目录无法创建，或文件无法写入、替换。
        TypeError: ``value`` 里有 JSON 无法表示的对象。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    """按行读取 JSONL，跳过空行，保留原来的顺序。

    Args:
        path (pathlib.Path): UTF-8 编码的 JSONL 文件。每一非空行是一个 JSON 对象。

    Returns:
        list[dict]: 按文件顺序排列的记录。

    Raises:
        OSError: 文件无法读取。
        json.JSONDecodeError: 某一非空行不是合法 JSON。
    """
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """用一批记录替换整个 JSONL 文件。

    先写入临时文件再替换，避免中途失败时破坏原来的文件。

    Args:
        path (pathlib.Path): 要写入的 UTF-8 JSONL 文件。父目录不存在时会创建。
        rows (list[dict]): 按这个顺序写入的记录。每个元素是一行。

    Raises:
        OSError: 目录无法创建，或文件无法写入、替换。
        TypeError: 某条记录里有 JSON 无法表示的对象。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temp.replace(path)


def normalize_text(text: str) -> str:
    """整理空白，同时保留正负号、单位和证券代码。

    统一成 NFC，去掉不可见的零宽字符，把连续空行收成最多一个空行。数字、百分号和代码里的字符保持原样。

    Args:
        text (str): 待整理的正文。

    Returns:
        str: 去掉首尾空白后的正文。
    """
    text = unicodedata.normalize("NFC", text).replace("\xa0", " ")
    text = re.sub("[\u200b\ufeff]", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_html(fragment: str) -> str:
    """从已经选中的文章 HTML 里抽出正文，并保留段落和表格的边界。

    导航、脚本和页脚会去掉。表格变成用竖线分开的文本行，方便后面按行阅读。

    Args:
        fragment (str): 文章节点的 HTML 片段，不是整页。

    Returns:
        str: 整理过空白的纯文本。
    """
    soup = BeautifulSoup(fragment, "html.parser")
    for tag in soup.select("script, style, noscript, nav, footer, form"):
        tag.decompose()
    for table in soup.find_all("table"):
        rows = [
            " | ".join(
                cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])
            )
            for row in table.find_all("tr")
        ]
        table.replace_with("\n" + "\n".join(rows) + "\n")
    for tag in soup.find_all("br"):
        tag.replace_with("\n")
    for tag in soup.find_all(["p", "div", "li", "blockquote", "h1", "h2", "h3"]):
        tag.insert_before("\n")
        tag.append("\n")
    return normalize_text(soup.get_text())


def article_record(snapshot: dict) -> dict:
    """把一篇原始 HTML 或手工正文，转成可以追踪来源的清洗记录。

    Args:
        snapshot (dict): 一篇文章的原始记录。有 ``body_html`` 时按 HTML 清洗，否则读取 ``text``。
            必须包含 ``source_url``。标题、作者和时间可以缺省。

    Returns:
        dict: 包含 ``text`` 和 ``metadata``。``text`` 是清洗后的正文。``metadata`` 记录来源 URL、稳定的
        ``source_id``、正文修订号，以及 ``kind="article"``。

    Raises:
        ValueError: 清洗后的正文是空的。通常是选中的 DOM 节点不对，或导出的正文是空的。
        KeyError: 缺少 ``source_url``，或者 HTML 和纯文本字段都不存在。
    """
    text = (
        clean_html(snapshot["body_html"])
        if "body_html" in snapshot
        else normalize_text(snapshot["text"])
    )
    if not text:
        raise ValueError("Empty article; verify the selected DOM node or export.")
    url = snapshot["source_url"]
    meta = {
        key: snapshot.get(key, "")
        for key in ["title", "author", "published_at", "fetched_at"]
    }
    return {
        "text": text,
        "metadata": {
            **meta,
            "source_url": url,
            "source_id": snapshot.get("source_id") or digest(url),
            "kind": "article",
            "representation": "original_text",
            "clean_version": CLEAN_VERSION,
            "revision": digest(text),
            "raw_path": snapshot.get("raw_path", ""),
        },
    }


def to_documents(records: list[dict]) -> list[Document]:
    """按 token 切分记录，并为每个片段保留来源和稳定 ID。

    片段大约 700 个 token，重叠大约 100 个 token，优先在段落和中文句号处切开。标题会加在片段前面。相同内容只保留一条。

    Args:
        records (list[dict]): ``article_record`` 或视频处理产出的记录。每条都有 ``text`` 和 ``metadata``。

    Returns:
        list[langchain_core.documents.Document]: 去重后的片段。``page_content`` 是送去编码的文本，
        ``metadata`` 保留来源、时间范围和片段编号。

    Raises:
        ValueError: 某个片段是空的，或加上标题后超过 8191 个 token。
        KeyError: 记录缺少切分所需的元数据字段。
    """
    tokenizer = tiktoken.get_encoding("cl100k_base")
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=700,
        chunk_overlap=100,
        disallowed_special=(),
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    documents = {}
    for record in records:
        meta = record["metadata"]
        for i, part in enumerate(splitter.split_text(normalize_text(record["text"]))):
            title = normalize_text(meta.get("title", ""))[:300]
            text = f"标题：{title}\n{part}" if title else part
            if (
                not text.strip()
                or len(tokenizer.encode(text, disallowed_special=())) > 8191
            ):
                raise ValueError("Empty or oversized embedding input.")
            identity = {
                "source": meta["source_id"],
                "revision": meta["revision"],
                "start": meta.get("start_sec"),
                "end": meta.get("end_sec"),
                "representation": meta["representation"],
                "chunk": i,
                "text": text,
                "chunk_version": CHUNK_VERSION,
            }
            doc_id = digest(json.dumps(identity, ensure_ascii=False, sort_keys=True))
            documents[doc_id] = Document(
                id=doc_id,
                page_content=text,
                metadata={
                    **meta,
                    "chunk_id": doc_id,
                    "chunk_index": i,
                    "chunk_version": CHUNK_VERSION,
                },
            )
    return list(documents.values())


def embedding_spec() -> dict:
    """返回当前文本向量空间的身份，用来判断旧索引还能不能直接复用。

    模型、维度、归一化方式和相似度只要有一项不同，就应该另建索引。

    Returns:
        dict: 包含提供方、接口地址、模型名、维度、``normalization="l2"`` 和 ``metric="inner_product"``。
        维度默认是 3072，可以用环境变量 ``EMBEDDING_DIMENSIONS`` 改。
    """
    return {
        "provider": "openai",
        "base_url": OPENAI_BASE,
        "model": os.getenv("EMBEDDING_MODEL", "text-embedding-3-large"),
        "dimensions": int(os.getenv("EMBEDDING_DIMENSIONS", "3072")),
        "normalization": "l2",
        "metric": "inner_product",
        "query_format": "raw-text",
    }


def openai_embeddings(spec: dict | None = None) -> OpenAIEmbeddings:
    """按给定配置创建 LangChain 的 OpenAI 向量客户端，此时还不发送请求。

    Args:
        spec (dict | None): ``embedding_spec`` 返回的那种配置。缺省时读取当前环境变量。

    Returns:
        langchain_openai.OpenAIEmbeddings: 指向 OpenAI 官方接口的客户端。批量大小是 32，超时 90 秒，最多重试 3 次。

    Raises:
        ValueError: 配置不是 OpenAI 官方接口。
        KeyError: 环境变量 ``OPENAI_API_KEY`` 不存在。
    """
    spec = spec or embedding_spec()
    if spec["provider"] != "openai" or spec["base_url"] != OPENAI_BASE:
        raise ValueError("This constructor only supports the official OpenAI endpoint.")
    return OpenAIEmbeddings(
        model=spec["model"],
        dimensions=spec["dimensions"],
        base_url=OPENAI_BASE,
        api_key=os.environ["OPENAI_API_KEY"],
        check_embedding_ctx_length=False,
        chunk_size=32,
        max_retries=3,
        request_timeout=90,
    )


def unit_rows(vectors: Any) -> np.ndarray:
    """检查向量矩阵，并按行做 L2 归一化。

    入库和查询都先经过这里。每一行变成单位长度之后，内积就等于余弦相似度，分数越大越接近。

    Args:
        vectors (Any): 可以转成二维数组的向量。转换后的形状是 ``(N, D)``。``N`` 是向量条数，
            ``D`` 是维度。单条查询要先包成一行。dtype: float32。

    Returns:
        numpy.ndarray: 按行归一化后的矩阵，形状 ``(N, D)``，内存连续。每一行的 L2 范数是 1。dtype: float32。

    Raises:
        ValueError: 输入转不成非空的二维数组，含有非有限数值，或者某一行是零向量。
    """
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not len(matrix) or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonempty finite 2-D vector matrix.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms <= 0).any():
        raise ValueError("Zero vectors cannot be normalized.")
    return np.ascontiguousarray(matrix / norms)


def cached_embeddings(
    documents: list[Document], embeddings: Any, spec: dict, cache: Path
) -> np.ndarray:
    """按提供方、模型、维度和原文缓存已经成功的向量。

    缓存里已有的文本直接读取。缺失的文本每 32 条请求一次，成功后立刻写入 SQLite。某一次请求失败时，那一批不会写入缓存，已经成功的批次仍然保留。

    Args:
        documents (list[langchain_core.documents.Document]): 要编码的片段。使用每条的 ``page_content``。
        embeddings (Any): 提供 ``embed_documents`` 的客户端。它接收一批文本，返回同样条数的向量。
        spec (dict): ``embedding_spec`` 那种配置。它和原文一起组成缓存键。
        cache (pathlib.Path): SQLite 缓存文件。父目录不存在时会创建。

    Returns:
        numpy.ndarray: 与 ``documents`` 顺序一致的单位向量矩阵，形状 ``(N, D)``。``N`` 是文档条数，
        ``D`` 是 ``spec["dimensions"]``。dtype: float32。

    Raises:
        ValueError: 没有文档，接口返回的形状不对，或者缓存里的维度和配置不一致。
        OSError: 缓存文件无法创建或写入。
    """
    if not documents:
        raise ValueError("No documents to embed.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    namespace = json.dumps(spec, sort_keys=True)
    keys = [digest(namespace + "\0" + doc.page_content) for doc in documents]
    output = [None] * len(documents)
    with sqlite3.connect(cache) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )
        missing = []
        for i, key in enumerate(keys):
            row = conn.execute(
                "SELECT vector FROM embeddings WHERE key=?", (key,)
            ).fetchone()
            if row is None:
                missing.append(i)
            else:
                output[i] = np.frombuffer(row[0], dtype="<f4").copy()
        for start in range(0, len(missing), 32):
            indices = missing[start : start + 32]
            batch = unit_rows(
                embeddings.embed_documents([documents[i].page_content for i in indices])
            )
            if batch.shape != (len(indices), spec["dimensions"]):
                raise ValueError("The API returned an unexpected vector shape.")
            for i, vector in zip(indices, batch):
                output[i] = vector
                conn.execute(
                    "INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                    (keys[i], vector.astype("<f4").tobytes()),
                )
            conn.commit()
    matrix = unit_rows(output)
    if matrix.shape[1] != spec["dimensions"]:
        raise ValueError("Cached vector dimension mismatch.")
    return matrix


def save_snapshot(
    directory: Path, documents: list[Document], vectors: Any, spec: dict
) -> None:
    """把文档和向量写入一个新的快照目录。

    目录里有 FAISS 索引、NumPy 矩阵、JSONL 正文，以及最后写入的清单。目录必须还不存在，这样不会盖住正在使用的快照。

    Args:
        directory (pathlib.Path): 新的快照目录。
        documents (list[langchain_core.documents.Document]): 与向量逐行对应的正文。每条都要有唯一的非空 ``id``。
        vectors (Any): 与文档顺序一致的向量，形状 ``(N, D)``。``N`` 是文档条数，``D`` 必须等于
            ``spec["dimensions"]``。函数会再次做 L2 归一化。dtype: float32。
        spec (dict): 写入清单的模型配置，读取时用来确认向量空间没有变。

    Raises:
        ValueError: 文档条数和向量对不上，维度不一致，或者文档 ID 为空、重复。
        FileExistsError: ``directory`` 已经存在。
        OSError: 目录或其中的文件无法写入。
    """
    matrix = unit_rows(vectors)
    if matrix.shape != (len(documents), spec["dimensions"]):
        raise ValueError("Document/vector counts or dimensions do not match.")
    ids = [doc.id for doc in documents]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("Every document needs a unique nonempty ID.")
    directory.mkdir(parents=True, exist_ok=False)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    faiss.write_index(index, str(directory / "index.faiss"))
    np.save(directory / "vectors.npy", matrix, allow_pickle=False)
    write_jsonl(
        directory / "documents.jsonl",
        [
            {"id": doc.id, "page_content": doc.page_content, "metadata": doc.metadata}
            for doc in documents
        ],
    )
    manifest = {
        "schema": 1,
        "created_at": utc_now(),
        "count": len(documents),
        "embedding": spec,
        "checksums": {
            name: file_digest(directory / name)
            for name in ["index.faiss", "vectors.npy", "documents.jsonl"]
        },
    }
    write_json(directory / "manifest.json", manifest)  # Written last: commit marker.


@dataclass
class Snapshot:
    """一份只读的向量快照：FAISS 索引、原始矩阵，以及同一顺序的正文。

    Attributes:
        index (faiss.Index): 用内积做精确搜索的索引。第 ``i`` 条向量对应 ``documents[i]``。
        vectors (numpy.ndarray): 与正文按行对齐的单位向量，形状 ``(N, D)``。``N`` 是文档条数，
            ``D`` 是向量维度。dtype: float32。
        documents (list[langchain_core.documents.Document]): 与 ``vectors`` 同一顺序的正文和元数据。
        manifest (dict): 快照清单，包含模型配置、文档条数和各文件的校验和。
    """

    index: Any
    vectors: np.ndarray
    documents: list[Document]
    manifest: dict

    def search_by_vector(
        self, vector: Any, k: int = 5, where: dict | None = None
    ) -> list[tuple[Document, float]]:
        """用一条已经在同一向量空间里的查询，找出最接近的正文。

        查询会先做 L2 归一化，返回的分数是余弦相似度，越大越接近。给出 ``where`` 时，只在元数据完全相等的文档里计算，不再先用索引搜完全部再丢弃。

        Args:
            vector (Any): 一条查询向量，长度为 ``D``，必须和索引维度相同。dtype: float32。
            k (int): 最多返回的条数，至少为 1。
            where (dict | None): 元数据等值条件。键是字段名，值必须和文档 ``metadata`` 里的值相等。
                缺省时直接搜索 FAISS 索引。

        Returns:
            list[tuple[langchain_core.documents.Document, float]]: 按分数从高到低排列的命中。
            每个元素是 ``(document, score)``。``document`` 是对应正文，``score`` 是余弦相似度。
            没有符合条件的文档时返回空列表。

        Raises:
            ValueError: 查询维度和索引不一致，``k`` 小于 1，或者查询向量无法归一化。
        """
        query = unit_rows([vector])
        if query.shape[1] != self.index.d or k < 1:
            raise ValueError("Wrong query dimension or nonpositive k.")
        if where is not None:
            eligible = np.array(
                [
                    i
                    for i, doc in enumerate(self.documents)
                    if all(doc.metadata.get(key) == val for key, val in where.items())
                ],
                dtype=int,
            )
            if not len(eligible):
                return []
            scores = np.asarray(self.vectors[eligible] @ query[0])
            order = np.argsort(-scores, kind="stable")[:k]
            return [(self.documents[int(eligible[j])], float(scores[j])) for j in order]
        scores, positions = self.index.search(query, min(k, len(self.documents)))
        return [
            (self.documents[int(i)], float(score))
            for i, score in zip(positions[0], scores[0])
            if i >= 0
        ]


def load_snapshot(directory: Path, expected_spec: dict | None = None) -> Snapshot:
    """读取本地快照，并核对模型配置和文件是否被改过。

    Args:
        directory (pathlib.Path): ``save_snapshot`` 写出的目录，里面要有清单、索引、向量和正文。
        expected_spec (dict | None): 调用方期望的模型配置。给出时必须和清单里的配置完全相同。

    Returns:
        Snapshot: 索引、向量矩阵、正文和清单都已对齐的只读快照。

    Raises:
        ValueError: 清单版本、模型配置、校验和、行数或维度有任何一项对不上。
        OSError: 某个快照文件无法读取。
    """
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1 or (
        expected_spec is not None and manifest["embedding"] != expected_spec
    ):
        raise ValueError("Snapshot schema or embedding model/configuration mismatch.")
    for name in ["index.faiss", "vectors.npy", "documents.jsonl"]:
        if file_digest(directory / name) != manifest["checksums"][name]:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    index = faiss.read_index(str(directory / "index.faiss"))
    vectors = np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False)
    documents = [Document(**row) for row in read_jsonl(directory / "documents.jsonl")]
    if (
        index.ntotal != len(documents)
        or vectors.shape != (len(documents), index.d)
        or index.d != manifest["embedding"]["dimensions"]
        or len(documents) != manifest["count"]
    ):
        raise ValueError("Snapshot row alignment or dimensionality is invalid.")
    return Snapshot(index, vectors, documents, manifest)


def search(
    snapshot: Snapshot,
    query: str,
    embeddings: Any,
    k: int = 5,
    where: dict | None = None,
) -> list[tuple[Document, float]]:
    """用保存语料时的同一套模型配置，把问题编码后再检索。

    Args:
        snapshot (Snapshot): 已经核对过模型配置的快照。
        query (str): 用户的问题。空白字符串会被拒绝。
        embeddings (Any): 提供 ``embed_query`` 的客户端，必须和快照属于同一个向量空间。
        k (int): 最多返回的条数。
        where (dict | None): 传给 ``Snapshot.search_by_vector`` 的元数据等值条件。

    Returns:
        list[tuple[langchain_core.documents.Document, float]]: 按余弦相似度从高到低排列的
        ``(document, score)``。

    Raises:
        ValueError: 问题是空的，或查询向量和快照无法一起搜索。
    """
    if not query.strip():
        raise ValueError("Query must not be empty.")
    return snapshot.search_by_vector(embeddings.embed_query(query), k, where)


def main() -> None:
    """提供清洗、建库、搜索和查看快照四个命令。

    ``clean`` 把一篇原始文章写成 JSONL。``index`` 切分、编码并保存新快照。``search`` 用同一配置检索。
    ``inspect`` 只读取本地快照，不调用模型接口。
    """
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    clean = subs.add_parser("clean")
    clean.add_argument("snapshot", type=Path)
    clean.add_argument("--out", type=Path, required=True)
    build = subs.add_parser("index")
    build.add_argument("inputs", nargs="+", type=Path)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument(
        "--cache", type=Path, default=Path("data/embedding_cache.sqlite")
    )
    query = subs.add_parser("search")
    query.add_argument("index", type=Path)
    query.add_argument("query")
    query.add_argument("--kind", choices=["article", "video"])
    query.add_argument("--k", type=int, default=5)
    inspect = subs.add_parser("inspect")
    inspect.add_argument("index", type=Path)
    args = parser.parse_args()
    if args.command == "clean":
        raw = json.loads(args.snapshot.read_text(encoding="utf-8"))
        raw["raw_path"] = str(args.snapshot)
        write_jsonl(args.out, [article_record(raw)])
    elif args.command == "index":
        records = [row for path in args.inputs for row in read_jsonl(path)]
        docs, spec = to_documents(records), embedding_spec()
        vectors = cached_embeddings(docs, openai_embeddings(spec), spec, args.cache)
        save_snapshot(args.out, docs, vectors, spec)
        print(json.dumps({"documents": len(docs), "shape": list(vectors.shape)}))
    elif args.command == "inspect":
        snapshot = load_snapshot(args.index)
        print(json.dumps(snapshot.manifest, ensure_ascii=False, indent=2))
        print("first vector:", snapshot.vectors[0, :8].tolist())
        print("first document:", snapshot.documents[0].page_content[:200])
    else:
        spec = embedding_spec()
        snapshot = load_snapshot(args.index, spec)
        hits = search(
            snapshot,
            args.query,
            openai_embeddings(spec),
            args.k,
            {"kind": args.kind} if args.kind else None,
        )
        for doc, score in hits:
            print(
                json.dumps(
                    {
                        "cosine": score,
                        "text": doc.page_content,
                        "metadata": doc.metadata,
                    },
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
