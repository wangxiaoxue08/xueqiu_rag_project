"""用 Gemini 给真实视频片段做向量，并写入单独的 FAISS 快照。

这组向量和 OpenAI 文本向量不是同一个空间，不能放进文本索引里一起搜索。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_core.documents import Document

from pipeline import (
    digest,
    file_digest,
    load_snapshot,
    save_snapshot,
    unit_rows,
    write_json,
)
from video_to_text import probe, run_ffmpeg, windows

# 视频向量的空间身份。文字问题和视频字节都使用这一套维度与归一化。
SPEC = {
    "provider": "google",
    "model": "gemini-embedding-2",
    "dimensions": 3072,
    "normalization": "l2",
    "metric": "inner_product",
    "query_format": "task: search result | query: {query}",
    "document_format": "video/mp4",
}


def extract_clip(video: Path, target: Path, start: float, end: float) -> None:
    """从原视频切出一个较小的可播放片段，原文件保持不动。

    画面高度缩到 480 像素，方便控制上传大小。

    Args:
        video (pathlib.Path): 原视频。
        target (pathlib.Path): 要写出的 MP4 路径。
        start (float): 片段起点，单位是秒，相对原视频开头。
        end (float): 片段终点，单位是秒。

    Raises:
        subprocess.CalledProcessError: FFmpeg 切分失败。
        FileNotFoundError: 系统里找不到 ``ffmpeg``。
    """
    run_ffmpeg(
        [
            "-ss",
            str(start),
            "-i",
            str(video),
            "-t",
            str(end - start),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-vf",
            "scale=-2:480",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-movflags",
            "+faststart",
            str(target),
        ]
    )


def embed_video(client: genai.Client, clip: Path) -> list[float]:
    """把视频文件本身编成向量，而不是转写或画面描述。

    Args:
        client (google.genai.Client): 已配置密钥的 Gemini 客户端。
        clip (pathlib.Path): 一个 MP4 片段。时长要在 120 秒以内，文件要小于 10 MB。

    Returns:
        list[float]: 一条长度为 ``SPEC["dimensions"]`` 的向量。默认长度是 3072。

    Raises:
        ValueError: 片段超过时长或大小限制，或接口没有恰好返回一条向量。
        OSError: 片段文件无法读取。
    """
    if probe(clip)["duration"] > 120:
        raise ValueError("Use shorter clips.")
    if clip.stat().st_size > 10_000_000:
        raise ValueError(
            "Use a smaller derivative or the provider Files API for this clip."
        )
    result = client.models.embed_content(
        model=SPEC["model"],
        contents=[types.Part.from_bytes(data=clip.read_bytes(), mime_type="video/mp4")],
        config=types.EmbedContentConfig(output_dimensionality=SPEC["dimensions"]),
    )
    if len(result.embeddings) != 1:
        raise ValueError("Expected exactly one vector per video clip.")
    return result.embeddings[0].values


def build_native(video: Path, source_url: str, directory: Path, work: Path) -> None:
    """把缓存好的 30 秒片段编成向量，并连同可回放的文件路径一起保存。

    相邻片段重叠 3 秒。已经算出的向量保存在工作目录里，重复运行时不再请求接口。快照目录必须是新的。

    Args:
        video (pathlib.Path): 原视频。
        source_url (str): 来源页面，写入每个片段的元数据。
        directory (pathlib.Path): 新的 FAISS 快照目录。这里只保存 Gemini 视频向量。
        work (pathlib.Path): 存放切好的 MP4 和单片段向量缓存的目录。

    Raises:
        ValueError: 某个片段不符合接口限制，或快照内容无法保存。
        FileExistsError: ``directory`` 已经存在。
        subprocess.CalledProcessError: 切分视频失败。
    """
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    asset = file_digest(video)
    configuration = {
        **SPEC,
        "clip_window": 30,
        "overlap": 3,
        "height": 480,
        "version": 1,
    }
    namespace = digest(asset + json.dumps(configuration, sort_keys=True))
    documents, vectors = [], []
    for start, end in windows(probe(video)["duration"], window=30, overlap=3):
        folder = work / namespace / f"{start:.3f}_{end:.3f}"
        folder.mkdir(parents=True, exist_ok=True)
        clip, cached = folder / "clip.mp4", folder / "embedding.npy"
        if not clip.exists():
            extract_clip(video, clip, start, end)
        if cached.exists():
            vector = np.load(cached, allow_pickle=False)
        else:
            vector = unit_rows([embed_video(client, clip)])[0]
            np.save(cached, vector, allow_pickle=False)
        doc_id = digest(namespace + source_url + f"|{start}|{end}")
        documents.append(
            Document(
                id=doc_id,
                page_content=f"视频片段 {start:.1f}–{end:.1f} 秒",
                metadata={
                    "source_id": digest(source_url + "|" + asset),
                    "source_url": source_url,
                    "kind": "video",
                    "representation": "native_video",
                    "asset_sha256": asset,
                    "start_sec": start,
                    "end_sec": end,
                    "video_path": str(video.resolve()),
                    "clip_path": str(clip.resolve()),
                    "chunk_id": doc_id,
                },
            )
        )
        vectors.append(vector)
    save_snapshot(directory, documents, vectors, SPEC)
    write_json(directory / "preprocessing.json", configuration)


def query_native(directory: Path, query: str) -> list[tuple[Document, float]]:
    """把文字问题编进同一个 Gemini 视频空间，再搜索视频片段。

    Args:
        directory (pathlib.Path): ``build_native`` 保存的快照目录。
        query (str): 用户的文字问题。函数会按 ``SPEC["query_format"]`` 包一层再编码。

    Returns:
        list[tuple[langchain_core.documents.Document, float]]: 最多 5 条 ``(document, score)``。
        ``score`` 是余弦相似度，越大越接近。文档元数据里的 ``start_sec`` 和 ``end_sec`` 单位是秒。

    Raises:
        ValueError: 快照的模型配置和 ``SPEC`` 不一致，或查询向量无法搜索。
        KeyError: 环境变量 ``GEMINI_API_KEY`` 不存在。
    """
    snapshot = load_snapshot(directory, SPEC)
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    result = client.models.embed_content(
        model=SPEC["model"],
        contents=SPEC["query_format"].format(query=query),
        config=types.EmbedContentConfig(output_dimensionality=SPEC["dimensions"]),
    )
    return snapshot.search_by_vector(result.embeddings[0].values, k=5)


def main() -> None:
    """提供视频建库和用文字搜索视频两个命令。

    ``index`` 读取本地视频并写入新快照。``search`` 用文字问题检索这份视频索引。
    """
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    build = subs.add_parser("index")
    build.add_argument("video", type=Path)
    build.add_argument("--source-url", required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--work", type=Path, default=Path("data/native_derived"))
    query = subs.add_parser("search")
    query.add_argument("index", type=Path)
    query.add_argument("query")
    args = parser.parse_args()
    if args.command == "index":
        build_native(args.video, args.source_url, args.out, args.work)
    else:
        for doc, score in query_native(args.index, args.query):
            print(json.dumps({"cosine": score, **doc.metadata}, ensure_ascii=False))


if __name__ == "__main__":
    main()
