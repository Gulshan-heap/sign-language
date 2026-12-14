"""Provider interfaces + shared HTTP retry helper."""
import asyncio
import os
import random

import httpx


class ProviderError(RuntimeError):
    pass


def need_key(env: str) -> str:
    v = os.getenv(env)
    if not v:
        raise ProviderError(f"{env} is not set (put it in samvaad/.env)")
    return v


_client: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10))
    return _client


RETRIES = {"n": 0}   # benchmarks read this to flag latencies that include backoff sleeps


async def request(method: str, url: str, retries: int = 3, **kw) -> httpx.Response:
    """HTTP call with exponential backoff on 429 / 5xx / network errors."""
    last = None
    for i in range(retries + 1):
        try:
            r = await client().request(method, url, **kw)
            if r.status_code in (429, 500, 502, 503, 504) and i < retries:
                RETRIES["n"] += 1
                wait = float(r.headers.get("retry-after", 0) or 0) or (2 ** i + random.random())
                await asyncio.sleep(min(wait, 20))
                continue
            if r.status_code >= 400:
                raise ProviderError(f"{url} -> HTTP {r.status_code}: {r.text[:300]}")
            return r
        except (httpx.TransportError, httpx.TimeoutException) as e:
            last = e
            if i < retries:
                RETRIES["n"] += 1
                await asyncio.sleep(2 ** i + random.random())
    raise ProviderError(f"{url} failed: {last!r}")


class ASR:
    name = "asr"

    async def transcribe(self, wav: bytes, lang: str | None) -> dict:
        """-> {"text": str, "lang": given or detected code}.  lang=None means auto-detect."""
        raise NotImplementedError


class MT:
    name = "mt"

    async def translate(self, text: str, src: str, tgt: str) -> str:
        raise NotImplementedError


class TTS:
    name = "tts"

    async def synth(self, text: str, lang: str, gender: str = "female", rate: int = 0) -> dict:
        """-> {"audio": bytes, "mime": str, "ttfb_ms": float}.  rate = speaking-rate change in percent."""
        raise NotImplementedError
