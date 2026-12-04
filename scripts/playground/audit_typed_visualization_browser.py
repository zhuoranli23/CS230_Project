"""Browser-level QA for the interactive typed-bimanual visualization.

The audit launches the installed Google Chrome through the Chrome DevTools
Protocol. It exercises the real generated HTML without an external web server
or a Playwright dependency, then writes a hash-bound JSON report and desktop /
mobile screenshots.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import websockets


DEFAULT_CHROME = Path(
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _json_from_url(url: str):
    with urlopen(url, timeout=2) as response:
        return json.loads(response.read().decode("utf-8"))


def _wait_for_page(port: int, html_uri: str, timeout: float = 30.0):
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            pages = _json_from_url(f"http://127.0.0.1:{port}/json/list")
            for page in pages:
                if page.get("type") == "page" and page.get("url") == html_uri:
                    return page
            for page in pages:
                if page.get("type") == "page":
                    return page
        except Exception as exc:  # Chrome may still be starting.
            last_error = exc
        time.sleep(0.1)
    raise RuntimeError(f"Chrome debugging page did not become ready: {last_error}")


class _CdpSession:
    def __init__(self, websocket):
        self.websocket = websocket
        self.next_id = 1
        self.console_issues = []

    def _record_event(self, message):
        method = message.get("method")
        params = message.get("params", {})
        if method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails", {})
            self.console_issues.append(
                {
                    "source": method,
                    "level": "error",
                    "text": details.get("text", "Uncaught runtime exception"),
                }
            )
        elif method == "Runtime.consoleAPICalled" and params.get("type") in {
            "warning",
            "error",
            "assert",
        }:
            parts = []
            for argument in params.get("args", []):
                parts.append(
                    str(argument.get("value", argument.get("description", "")))
                )
            self.console_issues.append(
                {
                    "source": method,
                    "level": params.get("type"),
                    "text": " ".join(parts),
                }
            )
        elif method == "Log.entryAdded":
            entry = params.get("entry", {})
            if entry.get("level") in {"warning", "error"}:
                self.console_issues.append(
                    {
                        "source": method,
                        "level": entry.get("level"),
                        "text": entry.get("text", ""),
                    }
                )

    async def command(self, method, params=None, timeout=30.0):
        command_id = self.next_id
        self.next_id += 1
        await self.websocket.send(
            json.dumps(
                {
                    "id": command_id,
                    "method": method,
                    "params": params or {},
                }
            )
        )
        while True:
            raw = await asyncio.wait_for(self.websocket.recv(), timeout=timeout)
            message = json.loads(raw)
            if message.get("id") == command_id:
                if "error" in message:
                    raise RuntimeError(
                        f"CDP {method} failed: {message['error']}"
                    )
                return message.get("result", {})
            self._record_event(message)

    async def evaluate(self, expression, *, await_promise=False, timeout=30.0):
        result = await self.command(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
            timeout=timeout,
        )
        if result.get("exceptionDetails"):
            raise RuntimeError(
                "Browser JavaScript failed: "
                + json.dumps(result["exceptionDetails"], ensure_ascii=True)
            )
        return result.get("result", {}).get("value")


async def _wait_for(session: _CdpSession, expression: str, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if await session.evaluate(expression):
            return
        await asyncio.sleep(0.15)
    raise RuntimeError(f"Browser condition timed out: {expression}")


async def _capture(session: _CdpSession, path: Path):
    result = await session.command(
        "Page.captureScreenshot",
        {
            "format": "png",
            "captureBeyondViewport": True,
            "fromSurface": True,
        },
        timeout=60.0,
    )
    path.write_bytes(base64.b64decode(result["data"]))


async def _run_browser_audit(websocket_url: str, screenshot_dir: Path):
    async with websockets.connect(websocket_url, max_size=None) as websocket:
        session = _CdpSession(websocket)
        await session.command("Page.enable")
        await session.command("Runtime.enable")
        await session.command("Log.enable")
        await session.command(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": 1440,
                "height": 1000,
                "deviceScaleFactor": 1,
                "mobile": False,
            },
        )
        await _wait_for(
            session,
            "document.readyState === 'complete' && "
            "typeof Plotly !== 'undefined' && "
            "document.getElementById('timeline-plot')?.data?.length > 0",
        )

        payload = await session.evaluate(
            """
            (() => {
              const data = JSON.parse(document.getElementById('visualization-data').textContent);
              const paths = Object.values(data.video_paths);
              return {
                video_count: data.video_names.length,
                entry_count: data.entries.length,
                row_count: new Set(data.entries.map(entry => entry.row)).size,
                action_definition_entry_count: data.entries.filter(entry => entry.layer === 'action').length,
                canonical_group_count: Object.keys(data.groups || {}).length,
                selector_option_count: document.getElementById('video-select').options.length,
                filter_count: document.querySelectorAll('[data-layer]').length,
                empty_label_count: data.entries.filter(entry => !String(entry.label || '').trim()).length,
                preferred_video_count: paths.filter(path => /_fps_20_compressed_crf_20\\.mp4$/.test(path)).length,
                downsampled_video_count: paths.filter(path => /_downsp_/.test(path)).length,
                video_paths: data.video_paths,
                first_video: data.video_names[0],
              };
            })()
            """
        )
        if payload["video_count"] < 1:
            raise ValueError("Visualization payload contains no videos")
        if payload["row_count"] != 11:
            raise ValueError("Typed visualization does not contain exactly 11 rows")
        if payload["selector_option_count"] != payload["video_count"]:
            raise ValueError("Video selector does not cover every payload video")
        if payload["filter_count"] != 4:
            raise ValueError("Visualization must expose four layer filters")
        if payload["empty_label_count"]:
            raise ValueError("Visualization contains empty timeline labels")
        if payload["preferred_video_count"] != payload["video_count"]:
            raise ValueError(
                "Not every video uses the preferred smooth fps-20 compressed clip"
            )
        if payload["downsampled_video_count"]:
            raise ValueError("Visualization unexpectedly selected downsampled video")

        first_interaction = await session.evaluate(
            """
            (() => {
              const plot = document.getElementById('timeline-plot');
              const selected = document.getElementById('video-select').value;
              const index = plot.data.findIndex(trace =>
                trace.meta?.video === selected && trace.meta?.layer === 'action'
              );
              if (index < 0) return {ok: false, reason: 'no action trace'};
              const trace = plot.data[index];
              plot.emit('plotly_click', {points: [{customdata: trace.customdata[0]}]});
              return {ok: true, selected, entry_id: trace.meta.entry_id};
            })()
            """
        )
        if not first_interaction.get("ok"):
            raise ValueError(first_interaction.get("reason"))
        await asyncio.sleep(0.5)
        inspector = await session.evaluate(
            """
            (() => {
              const root = document.getElementById('inspector');
              const headings = Array.from(root.querySelectorAll('h3')).map(node => node.textContent);
              const video = document.getElementById('video-player');
              return {
                title: root.querySelector('h2')?.textContent || '',
                headings,
                occurrence_button_count: root.querySelectorAll('.occurrence').length,
                current_video_source: video.currentSrc || video.src,
                video_ready_state: video.readyState,
                video_error: video.error ? {code: video.error.code, message: video.error.message} : null,
                current_time: video.currentTime,
              };
            })()
            """
        )
        required_sections = {
            "Preconditions",
            "Effects",
            "Canonical action semantics",
            "Cross-video group occurrences",
        }
        if not inspector["title"] or not required_sections <= set(
            inspector["headings"]
        ):
            raise ValueError("Action inspector is incomplete after a bar click")
        if inspector["video_error"]:
            raise ValueError(
                f"Preferred visualization video failed to load: {inspector['video_error']}"
            )

        filter_result = await session.evaluate(
            """
            (() => {
              const plot = document.getElementById('timeline-plot');
              const current = document.getElementById('video-select').value;
              const checkbox = document.querySelector('[data-layer="action"]');
              checkbox.checked = false;
              checkbox.dispatchEvent(new Event('change', {bubbles: true}));
              const hidden = plot.data
                .filter(trace => trace.meta?.video === current && trace.meta?.layer === 'action')
                .every(trace => trace.visible === false);
              checkbox.checked = true;
              checkbox.dispatchEvent(new Event('change', {bubbles: true}));
              const restored = plot.data
                .filter(trace => trace.meta?.video === current && trace.meta?.layer === 'action')
                .every(trace => trace.visible === true);
              return {hidden, restored};
            })()
            """
        )
        if not filter_result["hidden"] or not filter_result["restored"]:
            raise ValueError("Action layer filter did not hide and restore traces")

        selector_result = await session.evaluate(
            """
            (() => {
              const select = document.getElementById('video-select');
              if (select.options.length < 2) return {ok: false};
              select.value = select.options[1].value;
              select.dispatchEvent(new Event('change', {bubbles: true}));
              return {ok: true, selected: select.value};
            })()
            """
        )
        if not selector_result.get("ok"):
            raise ValueError("Video selector has no second video to test")
        await asyncio.sleep(0.4)
        selected_source = await session.evaluate(
            "document.getElementById('video-player').currentSrc || "
            "document.getElementById('video-player').src"
        )
        if selector_result["selected"] not in selected_source:
            raise ValueError("Video selector did not update the playback source")

        cross_video = await session.evaluate(
            """
            (() => {
              const data = JSON.parse(document.getElementById('visualization-data').textContent);
              const plot = document.getElementById('timeline-plot');
              const group = Object.values(data.groups).find(candidate =>
                new Set(candidate.occurrences.filter(item => item.rendered).map(item => item.video_name)).size > 1
              );
              if (!group) return {ok: false, reason: 'no cross-video group'};
              const source = group.occurrences.find(item => item.rendered);
              const target = group.occurrences.find(item => item.rendered && item.video_name !== source.video_name);
              const sourceEntry = data.entries.find(entry => entry.occurrence_id === source.occurrence_id);
              if (!sourceEntry || !target) return {ok: false, reason: 'missing rendered occurrence'};
              const select = document.getElementById('video-select');
              select.value = source.video_name;
              select.dispatchEvent(new Event('change', {bubbles: true}));
              const trace = plot.data.find(item => item.meta?.entry_id === sourceEntry.entry_id);
              plot.emit('plotly_click', {points: [{customdata: trace.customdata[0]}]});
              const button = Array.from(document.querySelectorAll('.occurrence')).find(item =>
                !item.disabled && item.textContent.startsWith(target.video_name)
              );
              if (!button) return {ok: false, reason: 'cross-video button missing'};
              button.click();
              return {
                ok: true,
                source_video: source.video_name,
                target_video: target.video_name,
                selected_video: select.value,
                group_id: group.group_id,
              };
            })()
            """
        )
        await asyncio.sleep(0.5)
        if (
            not cross_video.get("ok")
            or cross_video.get("selected_video") != cross_video.get("target_video")
        ):
            raise ValueError(
                "Cross-video occurrence navigation failed: "
                + json.dumps(cross_video, ensure_ascii=True)
            )

        desktop_layout = await session.evaluate(
            """
            (() => {
              const toolbar = document.querySelector('.toolbar').getBoundingClientRect();
              const video = document.querySelector('.video-band').getBoundingClientRect();
              const workspace = document.querySelector('.workspace').getBoundingClientRect();
              return {
                viewport_width: innerWidth,
                document_scroll_width: document.documentElement.scrollWidth,
                bands_ordered: toolbar.bottom <= video.top + 1 && video.bottom <= workspace.top + 1,
                plot_nonblank: document.querySelectorAll('#timeline-plot .trace').length > 0,
              };
            })()
            """
        )
        if not desktop_layout["bands_ordered"] or not desktop_layout["plot_nonblank"]:
            raise ValueError("Desktop visualization layout failed structural QA")
        desktop_path = screenshot_dir / "typed_bimanual_visualization_desktop.png"
        await _capture(session, desktop_path)

        await session.command(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": 390,
                "height": 844,
                "deviceScaleFactor": 1,
                "mobile": True,
            },
        )
        await asyncio.sleep(0.6)
        mobile_layout = await session.evaluate(
            """
            (() => {
              const toolbar = document.querySelector('.toolbar').getBoundingClientRect();
              const video = document.querySelector('.video-band').getBoundingClientRect();
              const timeline = document.querySelector('.timeline');
              const inspector = document.querySelector('.inspector').getBoundingClientRect();
              return {
                viewport_width: innerWidth,
                document_scroll_width: document.documentElement.scrollWidth,
                toolbar_video_ordered: toolbar.bottom <= video.top + 1,
                horizontal_timeline_scroll_available: timeline.scrollWidth > timeline.clientWidth,
                inspector_width: inspector.width,
                plot_nonblank: document.querySelectorAll('#timeline-plot .trace').length > 0,
              };
            })()
            """
        )
        if (
            mobile_layout["document_scroll_width"] > mobile_layout["viewport_width"] + 1
            or not mobile_layout["toolbar_video_ordered"]
            or not mobile_layout["horizontal_timeline_scroll_available"]
            or mobile_layout["inspector_width"] > mobile_layout["viewport_width"] + 1
            or not mobile_layout["plot_nonblank"]
        ):
            raise ValueError(
                "Mobile visualization layout failed structural QA: "
                + json.dumps(mobile_layout, ensure_ascii=True)
            )
        mobile_path = screenshot_dir / "typed_bimanual_visualization_mobile.png"
        await _capture(session, mobile_path)

        await asyncio.sleep(0.5)
        await session.evaluate("true")  # Drain any final console events.
        return {
            "payload": payload,
            "bar_click": first_interaction,
            "inspector": inspector,
            "layer_filter": filter_result,
            "video_selector": {
                **selector_result,
                "resolved_source": selected_source,
            },
            "cross_video_navigation": cross_video,
            "desktop_layout": desktop_layout,
            "mobile_layout": mobile_layout,
            "screenshots": {
                "desktop": str(desktop_path),
                "mobile": str(mobile_path),
            },
            "console_issues": session.console_issues,
        }


def audit_visualization(
    html_path: Path,
    output_path: Path,
    screenshot_dir: Path,
    chrome_path: Path,
):
    html_path = html_path.resolve()
    output_path = output_path.resolve()
    screenshot_dir = screenshot_dir.resolve()
    chrome_path = chrome_path.resolve()
    if not html_path.is_file():
        raise ValueError(f"Visualization HTML does not exist: {html_path}")
    if not chrome_path.is_file():
        raise ValueError(f"Google Chrome does not exist: {chrome_path}")
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    port = _free_port()
    html_uri = html_path.as_uri()
    with tempfile.TemporaryDirectory(prefix="paw-visualization-chrome-") as profile:
        process = subprocess.Popen(
            [
                str(chrome_path),
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--allow-file-access-from-files",
                "--autoplay-policy=no-user-gesture-required",
                f"--remote-debugging-port={port}",
                f"--user-data-dir={profile}",
                "--window-size=1440,1000",
                html_uri,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            page = _wait_for_page(port, html_uri)
            result = asyncio.run(
                _run_browser_audit(
                    page["webSocketDebuggerUrl"], screenshot_dir
                )
            )
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    if result["console_issues"]:
        raise ValueError(
            "Visualization emitted browser warnings/errors: "
            + json.dumps(result["console_issues"], ensure_ascii=True)
        )
    screenshot_records = {}
    for viewport, screenshot_path_text in result["screenshots"].items():
        screenshot_path = Path(screenshot_path_text)
        screenshot_records[viewport] = {
            "path": str(screenshot_path),
            "sha256": _sha256_file(screenshot_path),
            "bytes": screenshot_path.stat().st_size,
        }
    result["screenshots"] = screenshot_records
    report = {
        "schema_version": 1,
        "status": "PASS",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "html_path": str(html_path),
        "html_sha256": _sha256_file(html_path),
        "chrome_path": str(chrome_path),
        **result,
        "browser_console_warning_or_error_count": 0,
    }
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary_path, output_path)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--screenshot-dir", type=Path, required=True)
    parser.add_argument("--chrome", type=Path, default=DEFAULT_CHROME)
    args = parser.parse_args()
    report = audit_visualization(
        args.html, args.output, args.screenshot_dir, args.chrome
    )
    print(
        "Typed visualization browser QA PASS: "
        f"{report['payload']['video_count']} videos, "
        f"{report['payload']['entry_count']} entries, "
        f"{report['payload']['canonical_group_count']} groups"
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
