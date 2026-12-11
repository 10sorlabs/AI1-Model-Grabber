from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


FALLBACK_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = Path("/tmp/10sorlabs-runtime")

STARTUP_PAGE = b"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Starting AI1</title>
    <style>
      :root { color-scheme: dark; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
      * { box-sizing: border-box; }
      body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #0c0f14; color: #f7f9ff; }
      main { width: min(520px, calc(100vw - 40px)); padding: 38px; border: 1px solid #293142; border-radius: 18px; background: #11161f; }
      .spinner { width: 30px; height: 30px; margin-bottom: 24px; border: 3px solid #2b3548; border-top-color: #6f8cff; border-radius: 50%; animation: spin .8s linear infinite; }
      h1 { margin: 0 0 10px; font-size: clamp(28px, 6vw, 42px); letter-spacing: -.04em; }
      p { margin: 0; color: #aab6d0; line-height: 1.55; }
      @keyframes spin { to { transform: rotate(360deg); } }
      @media (prefers-reduced-motion: reduce) { .spinner { animation: none; border-top-color: #6f8cff; } }
    </style>
  </head>
  <body>
    <main>
      <div class="spinner" aria-hidden="true"></div>
      <h1>Starting AI1...</h1>
      <p>The pod is preparing the launcher. This page will continue automatically.</p>
    </main>
    <script>
      async function waitUntilReady() {
        try {
          const response = await fetch('/api/health', { cache: 'no-store' });
          if (response.ok) {
            window.location.reload();
            return;
          }
        } catch (_) {
          // The bootstrap server briefly hands the port to the real application.
        }
        window.setTimeout(waitUntilReady, 750);
      }
      waitUntilReady();
    </script>
  </body>
</html>
"""


class StartupServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class StartupHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.startswith("/api/"):
            body = b'{"status":"starting"}'
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
        else:
            body = STARTUP_PAGE
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


def start_startup_server(port: int) -> tuple[StartupServer, threading.Thread]:
    server = StartupServer(("0.0.0.0", port), StartupHandler)
    thread = threading.Thread(
        target=server.serve_forever,
        name="ai1-startup-server",
        daemon=True,
    )
    thread.start()
    return server, thread


def stop_startup_server(server: StartupServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def enabled(name: str, default: bool) -> bool:
    raw = os.getenv(name, "1" if default else "0")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def github_archive() -> Path:
    repository = os.getenv(
        "LAUNCHER_GITHUB_REPO", "10sorlabs/AI1-Model-Grabber"
    ).strip()
    ref = os.getenv("LAUNCHER_GITHUB_REF", "main").strip()
    if not repository or "/" not in repository or not ref:
        raise RuntimeError("Invalid LAUNCHER_GITHUB_REPO or LAUNCHER_GITHUB_REF.")

    request = urllib.request.Request(
        f"https://api.github.com/repos/{repository}/zipball/{ref}",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "10sorLabs-Launcher-Bootstrap/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        request.add_header("Authorization", f"Bearer {token}")

    temp_file = tempfile.NamedTemporaryFile(
        prefix="10sorlabs-", suffix=".zip", delete=False
    )
    temp_file.close()
    archive = Path(temp_file.name)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            with archive.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        return archive
    except Exception:
        archive.unlink(missing_ok=True)
        raise


def extract_runtime(archive: Path) -> Path:
    staging = Path(tempfile.mkdtemp(prefix="10sorlabs-runtime-"))
    try:
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                target = (staging / member.filename).resolve()
                if not target.is_relative_to(staging):
                    raise RuntimeError("Unsafe path in GitHub archive.")
            bundle.extractall(staging)

        candidates = [
            path.parent.parent
            for path in staging.rglob("launcher/app.py")
            if (path.parent.parent / "catalog" / "workflows.json").exists()
        ]
        if len(candidates) != 1:
            raise RuntimeError("GitHub archive does not contain a valid launcher.")

        source = candidates[0]
        metadata = {
            "repository": os.getenv("LAUNCHER_GITHUB_REPO"),
            "ref": os.getenv("LAUNCHER_GITHUB_REF"),
        }
        (source / ".launcher-source.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        if RUNTIME_ROOT.exists():
            shutil.rmtree(RUNTIME_ROOT)
        shutil.copytree(source, RUNTIME_ROOT)
        return RUNTIME_ROOT
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def select_source() -> Path:
    if not enabled("LAUNCHER_AUTO_UPDATE", True):
        print("10sorLabs launcher: using the version baked into the image.", flush=True)
        return FALLBACK_ROOT

    archive: Path | None = None
    try:
        print("10sorLabs launcher: checking GitHub for the current UI.", flush=True)
        archive = github_archive()
        source = extract_runtime(archive)
        print("10sorLabs launcher: current GitHub version loaded.", flush=True)
        return source
    except (urllib.error.URLError, zipfile.BadZipFile, RuntimeError, OSError) as exc:
        print(
            "10sorLabs launcher: GitHub update unavailable; "
            f"using the baked fallback ({type(exc).__name__}).",
            flush=True,
        )
        return FALLBACK_ROOT
    finally:
        if archive:
            archive.unlink(missing_ok=True)


def main() -> None:
    port = os.getenv("LAUNCHER_PORT", "3000")
    startup_server, startup_thread = start_startup_server(int(port))
    try:
        source = select_source()
    finally:
        stop_startup_server(startup_server, startup_thread)

    os.environ["LAUNCHER_SOURCE_ROOT"] = str(source)
    os.chdir(source)
    args = [
        sys.executable,
        "-m",
        "uvicorn",
        "launcher.app:app",
        "--app-dir",
        str(source),
        "--host",
        "0.0.0.0",
        "--port",
        port,
        "--proxy-headers",
        "--forwarded-allow-ips",
        "*",
    ]
    os.execv(sys.executable, args)


if __name__ == "__main__":
    main()

