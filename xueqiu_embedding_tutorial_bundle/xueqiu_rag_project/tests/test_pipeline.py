"""离线检查清洗、缓存、索引和检索是否保持一致。

这些测试不登录账号、不打开浏览器，也不调用付费接口。向量是人为构造的，只用来核对存储和排序。
"""

import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from langchain_core.documents import Document

from capture_xueqiu import media_candidate
from pipeline import (
    article_record,
    cached_embeddings,
    clean_html,
    load_snapshot,
    normalize_text,
    save_snapshot,
    to_documents,
    unit_rows,
)
from rag import build_graph
from video_to_text import extract_audio, extract_frames, probe, windows

SPEC = {
    "provider": "offline-fixture",
    "model": "fixture",
    "dimensions": 3,
    "normalization": "l2",
    "metric": "inner_product",
}


class FakeEmbeddings:
    """用固定向量代替 embedding 接口，方便检查缓存有没有重复请求。

    Attributes:
        document_calls (int): ``embed_documents`` 被调用的次数。
    """

    def __init__(self) -> None:
        """从零次调用开始计数。"""
        self.document_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """给每段文本返回同一个三维向量，并记下调用了一次。

        Args:
            texts (list[str]): 待编码的文本。内容不影响返回的数值。

        Returns:
            list[list[float]]: 与 ``texts`` 等长。每个向量都是 ``[3.0, 0.0, 0.0]``。
        """
        self.document_calls += 1
        return [[3.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        """返回固定的查询向量。

        Args:
            query (str): 查询文本。内容不影响返回值。

        Returns:
            list[float]: 三维向量 ``[1.0, 0.0, 0.0]``。
        """
        return [1.0, 0.0, 0.0]


@pytest.fixture
def sample_docs() -> list[Document]:
    """准备一条文章和两条视频文档。

    Returns:
        list[langchain_core.documents.Document]: 三条文档，``id`` 依次是 ``"0"``、``"1"``、``"2"``。
    """
    return [
        Document(
            id=str(i),
            page_content=f"资料{i}",
            metadata={"kind": kind, "chunk_id": str(i)},
        )
        for i, kind in enumerate(["article", "video", "video"])
    ]


def test_financial_cleaning_preserves_meaning() -> None:
    """清洗后去掉导航，并保留证券代码、负号、百分号和表格。"""
    raw = "<nav>导航</nav><p>$公司(SH600000)$ 净利润<b>-3.5%</b>，营收 2.1 亿。</p>"
    raw += "<table><tr><th>年份</th><th>EPS</th></tr><tr><td>2026</td><td>0.08</td></tr></table>"
    text = clean_html(raw)
    assert "导航" not in text
    for expected in ["SH600000", "-3.5%", "2.1 亿", "年份 | EPS", "2026 | 0.08"]:
        assert expected in text
    assert normalize_text(text) == text


def test_chunk_ids_and_token_boundaries() -> None:
    """长文会被切成多段，重复记录不会产生重复 ID，同一输入两次切分结果相同。"""
    raw = {
        "source_url": "https://example.invalid/article",
        "text": "收益下降-3.5%，营收2.1亿。" * 300,
    }
    record = article_record(raw)
    docs = to_documents([record, record])
    assert len(docs) > 1
    assert len({d.id for d in docs}) == len(docs)
    assert [d.id for d in docs] == [d.id for d in to_documents([record])]


def test_cache_avoids_repeated_api_calls(tmp_path, sample_docs) -> None:
    """相同文本第二次直接读缓存；换了模型就重新计算。"""
    embeddings = FakeEmbeddings()
    first = cached_embeddings(sample_docs, embeddings, SPEC, tmp_path / "cache.sqlite")
    second = cached_embeddings(sample_docs, embeddings, SPEC, tmp_path / "cache.sqlite")
    np.testing.assert_allclose(first, second)
    assert embeddings.document_calls == 1
    changed = {**SPEC, "model": "new-fixture"}
    cached_embeddings(sample_docs, embeddings, changed, tmp_path / "cache.sqlite")
    assert embeddings.document_calls == 2


def test_roundtrip_scores_filters_and_raw_vectors(tmp_path, sample_docs) -> None:
    """保存再读取后，余弦排序、按 kind 过滤，以及索引里的原始向量都还对得上。"""
    directory = tmp_path / "index"
    raw = [[1, 0, 0], [0, 1, 0], [0.6, 0.8, 0]]
    save_snapshot(directory, sample_docs, raw, SPEC)
    loaded = load_snapshot(directory, SPEC)
    hits = loaded.search_by_vector([10, 0, 0], k=3)
    assert [doc.id for doc, _ in hits] == ["0", "2", "1"]
    np.testing.assert_allclose([s for _, s in hits], [1, 0.6, 0], atol=1e-6)
    filtered = loaded.search_by_vector([1, 0, 0], k=3, where={"kind": "video"})
    assert [doc.id for doc, _ in filtered] == ["2", "1"]
    np.testing.assert_allclose(loaded.index.reconstruct(2), loaded.vectors[2])
    assert not loaded.search_by_vector([1, 0, 0], where={"kind": "absent"})


def test_mismatched_or_corrupt_snapshot_rejected(tmp_path, sample_docs) -> None:
    """模型配置不一致，或正文文件被改过时，拒绝加载快照。"""
    directory = tmp_path / "index"
    save_snapshot(directory, sample_docs, np.eye(3), SPEC)
    with pytest.raises(ValueError, match="mismatch"):
        load_snapshot(directory, {**SPEC, "model": "wrong"})
    with (directory / "documents.jsonl").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        load_snapshot(directory, SPEC)


def test_zero_and_bad_vectors_rejected() -> None:
    """零向量、含 NaN 的向量和空输入都不能归一化。"""
    for bad in [[[0, 0]], [[float("nan"), 1]], []]:
        with pytest.raises(ValueError):
            unit_rows(bad)


def test_no_snapshot_overwrite(tmp_path, sample_docs) -> None:
    """已经存在的快照目录不能被再次写入。"""
    directory = tmp_path / "index"
    save_snapshot(directory, sample_docs, np.eye(3), SPEC)
    with pytest.raises(FileExistsError):
        save_snapshot(directory, sample_docs, np.eye(3), SPEC)


def test_temporal_windows_and_media_urls() -> None:
    """时间窗口按重叠切到结尾，媒体地址只接受可下载的 HTTP 视频链接。"""
    assert list(windows(60)) == [(0, 60)]
    assert list(windows(121)) == [(0, 60), (55, 115), (110, 121)]
    assert media_candidate("https://example.invalid/a.m3u8?token=test")
    assert media_candidate("https://example.invalid/file", "video/mp4")
    assert not media_candidate("blob:https://example.invalid/id")
    assert not media_candidate("https://example.invalid/segment.ts")


def test_langgraph_executes_with_sources(tmp_path, sample_docs) -> None:
    """检索到的正文会进入回答提示，返回结果里同时带有引用编号。"""
    directory = tmp_path / "index"
    save_snapshot(directory, sample_docs, np.eye(3), SPEC)

    class FakeChat:
        """用固定回答代替聊天模型，并确认提示里带上了检索正文。"""

        def invoke(self, messages: list) -> SimpleNamespace:
            """检查最后一条消息包含第一条资料，然后返回固定回答。

            Args:
                messages (list): 发给模型的消息。最后一条应包含检索到的正文。

            Returns:
                types.SimpleNamespace: ``content`` 是固定回答文本。
            """
            assert "资料0" in messages[-1].content
            return SimpleNamespace(content="依据资料 [1]。")

    result = build_graph(
        load_snapshot(directory, SPEC), FakeEmbeddings(), FakeChat(), k=2
    ).invoke({"question": "测试问题"})
    assert result["answer"] == "依据资料 [1]。"
    assert result["sources"][0]["chunk_id"] == "0"


def test_real_ffmpeg_preprocessing(tmp_path) -> None:
    """用一段合成视频检查探测、音频导出和三帧抽取。"""
    video = tmp_path / "synthetic.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:r=10:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
    )
    info = probe(video)
    assert info["audio"] and info["video"]
    extract_audio(video, tmp_path / "audio.wav", 0, 1)
    assert (tmp_path / "audio.wav").stat().st_size > 1000
    frames = extract_frames(video, tmp_path, 0, 2)
    assert len(frames) == 3 and all(path.exists() for _, path in frames)


def test_qdrant_migration_and_restart(tmp_path, sample_docs) -> None:
    """向量迁到本地 Qdrant 后，重新打开仍能按原向量检索和过滤。"""
    pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient, models

    from migrate_qdrant import migrate

    directory = tmp_path / "index"
    save_snapshot(directory, sample_docs, np.eye(3), SPEC)
    db = str(tmp_path / "qdrant")
    client = QdrantClient(path=db)
    ids = migrate(load_snapshot(directory, SPEC), client, "test")
    client.close()
    client = QdrantClient(path=db)
    try:
        hits = client.query_points("test", query=[1.0, 0.0, 0.0], limit=1).points
        assert hits[0].id == ids[0]
        item = client.retrieve("test", ids=[ids[0]], with_vectors=True)[0]
        np.testing.assert_allclose(item.vector, [1, 0, 0])
        assert item.payload["page_content"] == "资料0"
        filtered = client.query_points(
            "test",
            query=[1.0, 0.0, 0.0],
            limit=5,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.kind", match=models.MatchValue(value="video")
                    )
                ]
            ),
        ).points
        assert len(filtered) == 2
    finally:
        client.close()


def test_openai_embedding_request_shape(monkeypatch) -> None:
    """文本向量请求发往官方路径，并带上配置里的维度和原文。"""
    from openai import _base_client

    from pipeline import openai_embeddings

    httpx = getattr(_base_client, "httpx2", None) or _base_client.httpx
    for key in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    seen = []

    def fake_send(self, request, **kwargs):
        """截获 embedding 请求，并返回与输入等长的固定向量。"""
        body = json.loads(request.content)
        seen.append(body)
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(
            200,
            request=request,
            json={
                "object": "list",
                "model": body["model"],
                "data": [
                    {"object": "embedding", "index": i, "embedding": [1.0, 0.0, 0.0]}
                    for i, _ in enumerate(body["input"])
                ],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            },
        )

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    spec = {
        **SPEC,
        "provider": "openai",
        "model": "text-embedding-3-large",
        "base_url": "https://api.openai.com/v1",
    }
    client = openai_embeddings(spec)
    assert client.embed_documents(["测试原文"])[0] == [1, 0, 0]
    assert client.embed_query("测试查询") == [1, 0, 0]
    assert seen[0]["dimensions"] == 3 and seen[0]["input"] == ["测试原文"]


def test_video_record_and_resume_without_api_calls(tmp_path, monkeypatch) -> None:
    """视频窗口记录时间范围；同一视频再处理时复用缓存，不再次转写。"""
    import video_to_text as video_module

    video = tmp_path / "synthetic.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:r=10:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
    )
    calls = []

    def transcribe(**kwargs):
        """记录转写模型名，并返回一段固定文字。"""
        calls.append(kwargs["model"])
        return SimpleNamespace(
            text="利润下降-2.1%", model_dump=lambda **kw: {"text": "利润下降-2.1%"}
        )

    fake_client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=transcribe))
    )
    monkeypatch.setattr(video_module, "OpenAI", lambda **kw: fake_client)
    monkeypatch.setattr(
        video_module, "describe_frames", lambda *args: "画面为蓝色，无可读财报。"
    )
    kwargs = {
        "video": video,
        "source_url": "https://example.invalid/video",
        "title": "测试",
        "output": tmp_path / "video.jsonl",
        "work": tmp_path / "derived",
    }
    first = video_module.process_video(**kwargs)
    second = video_module.process_video(**kwargs)
    assert first == second and len(calls) == 1
    assert first[0]["metadata"]["start_sec"] == 0
    assert first[0]["metadata"]["time_precision"] == "segment_window"
    assert "-2.1%" in first[0]["text"]


def test_native_video_request_contains_bytes(tmp_path) -> None:
    """原生视频向量请求携带 MP4 字节，并按配置的维度返回一条向量。"""
    pytest.importorskip("google.genai")
    from native_video import SPEC as native_spec
    from native_video import embed_video, extract_clip

    video = tmp_path / "synthetic.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:r=10:d=2",
            "-c:v",
            "libx264",
            str(video),
        ],
        check=True,
    )
    clip = tmp_path / "clip.mp4"
    extract_clip(video, clip, 0, 1)

    def fake_embed(**kwargs):
        """确认请求里是这段 MP4 的字节，并返回一条 3072 维向量。"""
        assert kwargs["model"] == "gemini-embedding-2"
        assert kwargs["contents"][0].inline_data.data == clip.read_bytes()
        assert kwargs["config"].output_dimensionality == native_spec["dimensions"]
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0] + [0.0] * 3071)]
        )

    client = SimpleNamespace(models=SimpleNamespace(embed_content=fake_embed))
    assert len(embed_video(client, clip)) == 3072
