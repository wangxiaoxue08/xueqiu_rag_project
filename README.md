# 雪球文本与视频向量检索参考项目

完整教程见 [xueqiu_text_video_embedding_tutorial.md](xueqiu_embedding_tutorial_bundle/xueqiu_rag_project/xueqiu_text_video_embedding_tutorial.md)。

交互式学习版：[xueqiu_text_video_embedding_tutorial.ipynb](xueqiu_embedding_tutorial_bundle/xueqiu_rag_project/xueqiu_text_video_embedding_tutorial.ipynb)。通过清洗前后对照、视频时间轴、向量几何图、缓存与 FAISS 实验、RAG 上下文和引用，逐步理解现有 Python 函数。默认使用人工数据和离线教学向量；真实 API、视频处理与可选扩展需手动开启。依赖和分词词表准备好后，可从头运行全部单元格；输出写入独立的 `data/notebook_runs/` 目录。

以下命令均在项目目录中执行。若当前位于本 README 所在目录，先运行：

```bash
cd xueqiu_embedding_tutorial_bundle/xueqiu_rag_project
```

安装开发工具后，在编辑器中选择项目的 `.venv/Scripts/python.exe`（Windows）或 `.venv/bin/python`（Linux/macOS）。`dev` 可选依赖包含 Jupyter 内核、pytest 和 Ruff：

```bash
uv sync --locked --extra dev
uv run --locked --extra dev python -m ipykernel install --sys-prefix --name xueqiu-rag --display-name "Python (xueqiu-rag)"
```

如需浏览器界面，可按需临时启动 JupyterLab（不加入项目依赖）：

```bash
uv run --locked --extra dev --with jupyterlab jupyter lab
```

OpenAI 路线：文章正文 / 视频转写与画面描述 → `text-embedding-3-large` → FAISS。
可选原生视频路线：真实视频片段 → `gemini-embedding-2` → 独立 FAISS 索引。
OpenAI 当前没有公开的原生视频 embedding API；这两个空间不能混用。

## 安装与离线验证

```bash
uv sync --frozen --all-extras
uv run --frozen --all-extras pytest -q
```

视频预处理与部分测试需要系统 FFmpeg / ffprobe。采集还需要：

```bash
uv run playwright install chromium
```

## 从人工示例开始

按 `.env.example` 创建自己的 `.env`，填入 API key 后：

```bash
uv run pipeline.py clean examples/manual_snapshot.json --out data/clean/demo.jsonl
uv run pipeline.py index data/clean/demo.jsonl --out data/index/demo_v1
uv run pipeline.py inspect data/index/demo_v1
uv run pipeline.py search data/index/demo_v1 "净息差受什么因素影响？"
uv run rag.py data/index/demo_v1 "示例文字如何解释净息差？"
```

`index`、`search`、`rag` 和真实视频理解会调用收费 API；离线测试不会。
索引输出目录必须是新目录，防止覆盖在用快照。重新建库会复用 SQLite embedding 缓存。

## 真实数据入口

```bash
uv run capture_xueqiu.py "真实雪球URL" --download
uv run video_to_text.py "自己的视频.mp4" --source-url "真实来源URL" --out data/clean/video.jsonl
```

采集器需要你正常登录并选定正文 CSS selector，未承诺稳定的雪球私有 API。
这里只提供代码，不含真实雪球原文、视频、浏览器会话或密钥。
