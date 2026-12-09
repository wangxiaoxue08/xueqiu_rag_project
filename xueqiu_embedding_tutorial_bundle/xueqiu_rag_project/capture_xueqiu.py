"""打开用户指定的一篇雪球页面，保存正文，并按需下载当时能够访问的视频。"""

from __future__ import annotations

import argparse
import http.cookiejar
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import BrowserContext, Page, Response, sync_playwright
from yt_dlp import YoutubeDL

from pipeline import digest, file_digest, utc_now, write_json


def media_candidate(url: str, mime: str = "") -> bool:
    """判断一个地址是不是可播放的 HTTP 媒体，排除 blob 地址和 TS 分片。

    Args:
        url (str): 页面或网络响应里的地址。
        mime (str): 响应的 Content-Type。可以带参数，例如 ``video/mp4; charset=binary``。

    Returns:
        bool: 地址是 http 或 https，并且扩展名或媒体类型像 MP4、HLS、DASH 或 WebM 时为真。
    """
    if urlsplit(url).scheme not in {"http", "https"}:
        return False
    path = urlsplit(url).path.lower()
    return path.endswith((".mp4", ".m3u8", ".mpd", ".webm")) or mime.split(";")[
        0
    ].lower() in {
        "video/mp4",
        "video/webm",
        "application/vnd.apple.mpegurl",
        "application/x-mpegurl",
        "application/dash+xml",
    }


def export_cookie_jar(cookies: list[dict], target: Path) -> None:
    """把当前浏览器会话写成只给这个域名使用的临时 cookie 文件。

    Args:
        cookies (list[dict]): Playwright 返回的 cookie。每条至少要有 ``name``、``value`` 和 ``domain``。
        target (pathlib.Path): Netscape 格式的 cookie 文件。写完后权限设为仅当前用户可读。

    Raises:
        KeyError: 某条 cookie 缺少 ``name``、``value`` 或 ``domain``。
        OSError: 文件无法写入，或当前系统不能修改文件权限。
    """
    jar = http.cookiejar.MozillaCookieJar(str(target))
    for item in cookies:
        expiry = item.get("expires", -1)
        domain = item["domain"]
        jar.set_cookie(
            http.cookiejar.Cookie(
                version=0,
                name=item["name"],
                value=item["value"],
                port=None,
                port_specified=False,
                domain=domain,
                domain_specified=domain.startswith("."),
                domain_initial_dot=domain.startswith("."),
                path=item.get("path", "/"),
                path_specified=True,
                secure=item.get("secure", False),
                expires=int(expiry) if expiry > 0 else None,
                discard=expiry <= 0,
                comment=None,
                comment_url=None,
                rest={},
                rfc2109=False,
            )
        )
    jar.save(ignore_discard=True, ignore_expires=True)
    target.chmod(0o600)


def download_media(
    context: BrowserContext, page: Page, media_url: str, destination: Path
) -> list[dict]:
    """用当前登录状态下载一个已经观察到的 MP4、HLS 或 DASH 地址。

    Args:
        context (playwright.sync_api.BrowserContext): 含有用户登录 cookie 的浏览器上下文。
        page (playwright.sync_api.Page): 正在打开的雪球页面，用来提供 Referer 和 User-Agent。
        media_url (str): 实际的 http 或 https 媒体地址，不能是 ``blob:`` 或文章页地址。
        destination (pathlib.Path): 保存 ``media.*`` 的目录。不存在时会创建。

    Returns:
        list[dict]: 下载完成的文件。每条包含 ``path``、``bytes`` 和 ``sha256``。

    Raises:
        ValueError: ``media_url`` 不是 http 或 https。
        OSError: 目录无法创建，或下载结果无法读取。
        yt_dlp.utils.DownloadError: 媒体地址无法下载。
    """
    if urlsplit(media_url).scheme not in {"http", "https"}:
        raise ValueError("Use the actual HTTP(S) media URL, not blob: or a page URL.")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="xueqiu_cookies_") as temp:
        cookie_file = Path(temp) / "cookies.txt"
        export_cookie_jar(context.cookies(), cookie_file)
        options = {
            "cookiefile": str(cookie_file),
            "noplaylist": True,
            "outtmpl": str(destination / "media.%(ext)s"),
            "merge_output_format": "mp4",
            "http_headers": {
                "Referer": page.url,
                "User-Agent": page.evaluate("navigator.userAgent"),
            },
            "retries": 2,
            "fragment_retries": 2,
            "quiet": True,
        }
        with YoutubeDL(options) as downloader:
            downloader.download([media_url])
    files = [
        path
        for path in destination.glob("media.*")
        if path.suffix not in {".part", ".ytdl"}
    ]
    return [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": file_digest(path)}
        for path in files
    ]


def capture(args: argparse.Namespace) -> Path:
    """打开一个雪球 URL，等用户确认页面后，保存选中的文章节点。

    浏览器使用持久化配置，方便沿用已经登录的会话。用户展开正文并播放视频后，脚本保存 HTML、正文节点和观察到的媒体地址。

    Args:
        args (argparse.Namespace): 命令行参数。``url`` 是雪球页面，``out`` 是原始数据目录，
            ``profile`` 是浏览器用户目录。``selector``、标题、作者和发布时间可以留空，留空时在终端询问。
            ``download`` 为真时，还可以接着下载一个媒体地址。

    Returns:
        pathlib.Path: 写出的 ``snapshot.json``。同目录还有整页 HTML、正文 HTML 和媒体候选清单。

    Raises:
        ValueError: 地址不是雪球页面，选择器匹配的节点不是恰好一个，或用户取消了采集。
        OSError: 输出目录已存在，或页面文件无法写入。
    """
    host = urlsplit(args.url).hostname or ""
    if host != "xueqiu.com" and not host.endswith(".xueqiu.com"):
        raise ValueError("This collector expects a Xueqiu page URL.")
    stamp = utc_now().replace(":", "-")
    destination = args.out / digest(args.url)[:16] / stamp
    destination.mkdir(parents=True, exist_ok=False)
    candidates = {}
    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            str(args.profile), headless=False
        )
        page = context.new_page()

        def observe(response: Response) -> None:
            """记下播放过程中出现的可下载媒体地址。

            Args:
                response (playwright.sync_api.Response): 浏览器收到的一个网络响应。
            """
            mime = response.headers.get("content-type", "")
            if media_candidate(response.url, mime):
                candidates[response.url] = {
                    "url": response.url,
                    "status": response.status,
                    "content_type": mime,
                }

        page.on("response", observe)
        response = page.goto(args.url, wait_until="domcontentloaded", timeout=60000)
        if response and response.status in {401, 403, 429}:
            print(
                f"Page returned {response.status}; resolve access normally in the browser or stop."
            )
        input(
            "请在浏览器正常登录、展开完整正文；如有视频请播放几秒。确认页面正确后按回车："
        )
        selector = (
            args.selector
            or input("输入 DevTools 已核对、只匹配正文的 CSS selector：").strip()
        )
        locator = page.locator(selector)
        if locator.count() != 1:
            raise ValueError(
                "The selector must match exactly one article body; inspect the live DOM."
            )
        body_html = locator.inner_html()
        print("正文预览：", locator.inner_text()[:240])
        if (
            input("确认是完整正文而非登录提示/导航/评论？输入 yes：").strip().lower()
            != "yes"
        ):
            raise ValueError("Capture cancelled; refine the selected article node.")
        dom_urls = page.locator("video, video source").evaluate_all(
            "els => els.flatMap(e => [e.currentSrc, e.src]).filter(Boolean)"
        )
        for url in dom_urls:
            if media_candidate(url):
                candidates.setdefault(
                    url, {"url": url, "status": None, "content_type": ""}
                )
        (destination / "page.html").write_text(page.content(), encoding="utf-8")
        (destination / "body.html").write_text(body_html, encoding="utf-8")
        write_json(destination / "media_candidates.json", list(candidates.values()))
        print("媒体候选已保存：", destination / "media_candidates.json")
        manifest = {
            "source_id": digest(args.url),
            "source_url": args.url,
            "title": args.title or page.title(),
            "author": args.author,
            "published_at": args.published_at,
            "fetched_at": utc_now(),
            "body_html": body_html,
            "selector": selector,
            "media": [],
        }
        if args.download:
            media_url = input(
                "粘贴已核对的可访问媒体 URL（不是 blob:；留空跳过）："
            ).strip()
            if media_url:
                manifest["media"] = download_media(
                    context, page, media_url, destination
                )
        write_json(destination / "snapshot.json", manifest)
        context.close()
    return destination / "snapshot.json"


def main() -> None:
    """提供一次只采集一个页面的交互命令。

    浏览器会停在打开的页面上，等用户登录、展开正文并确认选择器之后才保存。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--selector", default="")
    parser.add_argument("--title", default="")
    parser.add_argument("--author", default="")
    parser.add_argument("--published-at", default="")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--profile", type=Path, default=Path(".auth/xueqiu_profile"))
    parser.add_argument("--download", action="store_true")
    print(capture(parser.parse_args()))


if __name__ == "__main__":
    main()
