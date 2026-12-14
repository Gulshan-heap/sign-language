"""Share SAMVAAD over the Internet (no LAN needed): Cloudflare quick tunnel + access key.

    python server.py --public
-> prints  https://<random>.trycloudflare.com/?key=<secret>   - send this link to the others (works on mobile data).

* Cloudflare "quick tunnels" are free and need no account: `cloudflared` makes an outbound connection and Cloudflare
  gives a temporary HTTPS address (so phones allow the microphone/camera). The address changes on every start.
* Anyone who has the address could use the app and spend your API credits, so in public mode every request and
  WebSocket must carry the access key (from the link, then remembered in a cookie).
"""
import hmac
import os
import platform
import re
import secrets
import subprocess
import threading
import urllib.request
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs

HERE = Path(__file__).resolve().parent
BIN = HERE / "bin"
ACCESS = {"key": os.getenv("SAMVAAD_ACCESS_KEY") or None}
COOKIE = "samvaad_key"
DOWNLOAD = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"


class AccessKeyMiddleware:
    """Pure ASGI middleware (covers HTTP *and* WebSocket, which Starlette's BaseHTTPMiddleware does not)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        key = ACCESS["key"]
        if not key or scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers") or [])
        jar = SimpleCookie(headers.get(b"cookie", b"").decode("latin-1"))
        cookie = jar[COOKIE].value if COOKIE in jar else ""
        qkey = parse_qs(scope.get("query_string", b"").decode()).get("key", [""])[0]
        if hmac.compare_digest(cookie, key) or (qkey and hmac.compare_digest(qkey, key)):
            if qkey and scope["type"] == "http":           # remember the key so later requests need no ?key=
                async def send_with_cookie(msg):
                    if msg["type"] == "http.response.start":
                        msg["headers"] = list(msg.get("headers", [])) + [
                            (b"set-cookie", f"{COOKIE}={key}; Path=/; HttpOnly; SameSite=Lax; Max-Age=86400".encode())]
                    await send(msg)
                return await self.app(scope, receive, send_with_cookie)
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4401})
            return
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"text/html; charset=utf-8")]})
        await send({"type": "http.response.body", "body": (
            b"<body style='font-family:system-ui;background:#0f1220;color:#e8ebf7;padding:40px'><h2>SAMVAAD</h2>"
            b"<p>This server is private. Open the full link you were given (it ends with <code>?key=...</code>).</p>")})


def new_key() -> str:
    ACCESS["key"] = ACCESS["key"] or secrets.token_urlsafe(9)
    return ACCESS["key"]


def cloudflared() -> str:
    """Path to cloudflared: on PATH, or downloaded once (Windows x64) into samvaad/bin/."""
    for c in ("cloudflared", "cloudflared.exe"):
        try:
            subprocess.run([c, "--version"], capture_output=True, check=True)
            return c
        except (OSError, subprocess.CalledProcessError):
            pass
    exe = BIN / "cloudflared.exe"
    if not exe.exists():
        if platform.system() != "Windows":
            raise SystemExit("Install cloudflared first: https://developers.cloudflare.com/cloudflare-one/"
                             "connections/connect-networks/downloads/")
        BIN.mkdir(exist_ok=True)
        print("downloading cloudflared (one time, ~60 MB) from the official GitHub release ...")
        urllib.request.urlretrieve(DOWNLOAD, exe)
    return str(exe)


def start_tunnel(port: int, on_url) -> subprocess.Popen:
    """Start a quick tunnel to localhost:port; call on_url(public_url) once Cloudflare assigns the address."""
    p = subprocess.Popen([cloudflared(), "tunnel", "--no-autoupdate", "--url", f"http://localhost:{port}"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="ignore")

    def read():
        found = False
        for line in p.stdout:                      # keep draining so the pipe never blocks the tunnel
            m = None if found else re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m:
                found = True
                on_url(m.group(0))
    threading.Thread(target=read, daemon=True).start()
    return p
