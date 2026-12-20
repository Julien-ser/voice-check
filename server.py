"""Voice Check: one page, one endpoint. Run with: uvicorn server:app --host 127.0.0.1 --port 5070"""
import asyncio
import json
import os
import tempfile
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from model import SR, BadAudio, Calibration, Detector, decode

HERE = Path(__file__).parent
DATA = Path(os.environ.get("VC_DATA", Path.home() / ".local/share/paper-to-product"))
MAX_BYTES = 15 * 1024 * 1024
UPLOAD_SECONDS = 60
QUEUE_MAX = int(os.environ.get("VC_QUEUE_MAX", 4))       # running + waiting; beyond this, "busy"
PER_IP_HOUR = int(os.environ.get("VC_PER_IP_HOUR", 20))
PER_DAY = int(os.environ.get("VC_PER_DAY", 1000))        # hard ceiling for everyone together


class Limiter:
    """Sliding windows, in memory only: no addresses are ever written to disk."""

    def __init__(self, per_ip_hour, per_day, clock=time.monotonic):
        self.per_ip_hour, self.per_day, self.clock = per_ip_hour, per_day, clock
        self.ips, self.day = defaultdict(deque), deque()

    @staticmethod
    def _trim(q, cutoff):
        while q and q[0] < cutoff:
            q.popleft()

    def take(self, ip):
        now = self.clock()
        self._trim(self.day, now - 86400)
        for k in [k for k, q in self.ips.items() if q[-1] < now - 3600]:
            del self.ips[k]
        if len(self.day) >= self.per_day:
            return "Voice Check has hit its daily limit. It resets within 24 hours."
        q = self.ips[ip]
        self._trim(q, now - 3600)
        if len(q) >= self.per_ip_hour:
            return f"You've reached the limit of {self.per_ip_hour} checks an hour. Try again later."
        q.append(now)
        self.day.append(now)
        return None


def client_ip(request):
    # Visitors come browser -> Vercel -> Cloudflare tunnel -> here, and Vercel puts their address in the first header.
    # Someone calling the tunnel directly could fake it, which is why the daily cap for everyone together exists.
    h = request.headers
    return h.get("x-vercel-forwarded-for") or h.get("cf-connecting-ip") or request.client.host


def log_event(**event):
    """Usage numbers only: never audio, file names or addresses."""
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "events.jsonl", "a") as f:
        f.write(json.dumps({"t": int(time.time()), **event}) + "\n")


@asynccontextmanager
async def lifespan(app):
    if not hasattr(app.state, "detector"):  # tests put a fake one here
        app.state.detector = await asyncio.to_thread(
            Detector, DATA / "aasist4", int(os.environ.get("VC_WINDOWS", 4)))
    app.state.calibration = Calibration()
    app.state.limiter = Limiter(PER_IP_HOUR, PER_DAY)
    app.state.model_lock = asyncio.Lock()  # one clip at a time
    app.state.jobs = 0
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def headers(request, call_next):
    r = await call_next(request)
    r.headers["Content-Security-Policy"] = ("default-src 'self'; media-src 'self' blob:; object-src 'none'; "
                                            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["Referrer-Policy"] = "no-referrer"
    r.headers["Permissions-Policy"] = "microphone=(self), camera=(), geolocation=()"
    r.headers["Cache-Control"] = "no-cache"
    return r


async def save_body(request, f):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BYTES:
            raise HTTPException(413, "That file is over 15 MB. Trim it to the part you want checked.")
        f.write(chunk)
    f.flush()
    if not size:
        raise HTTPException(400, "That file is empty.")


def analyse(path, detector):
    y = decode(path)
    return detector.score(y), len(y) / SR


@app.post("/api/check")
async def check(request: Request, source: str = "upload"):
    s = request.app.state
    if int(request.headers.get("content-length") or 0) > MAX_BYTES:
        raise HTTPException(413, "That file is over 15 MB. Trim it to the part you want checked.")
    if s.jobs >= QUEUE_MAX:
        raise HTTPException(503, "Lots of people are checking clips right now. Try again in a minute.")
    if msg := s.limiter.take(client_ip(request)):
        raise HTTPException(429, msg)
    s.jobs += 1
    start = time.monotonic()
    source = source if source in ("upload", "mic", "sample") else "upload"
    try:
        with tempfile.NamedTemporaryFile(prefix="vc-") as f:  # deleted as soon as the clip is scored
            try:
                await asyncio.wait_for(save_body(request, f), UPLOAD_SECONDS)
            except asyncio.TimeoutError:
                raise HTTPException(408, "The upload took too long. Try a shorter clip.")
            async with s.model_lock:
                compute = time.monotonic()
                # shield: if the visitor leaves, the thread still runs, so keep holding the lock until it ends
                job = asyncio.create_task(asyncio.to_thread(analyse, f.name, s.detector))
                try:
                    score, seconds = await asyncio.shield(job)
                except asyncio.CancelledError:
                    await asyncio.wait([job])
                    raise
                compute = time.monotonic() - compute
    except BadAudio as e:
        log_event(event="bad_audio", source=source)
        raise HTTPException(422, str(e))
    finally:
        s.jobs -= 1
    verdict, fake_pct = s.calibration(score)
    log_event(event="check", source=source, verdict=verdict, score=round(score, 2), seconds=round(seconds, 1),
              compute_s=round(compute, 2), total_s=round(time.monotonic() - start, 2))
    return {"verdict": verdict, "fake_pct": fake_pct, "score": round(score, 2), "seconds": round(seconds, 1)}


@app.post("/api/event/{name}", status_code=204)
async def event(name: str, request: Request):
    """The three things the test is meant to measure besides use: was it useful, was it shared, do people want more."""
    if name not in ("view", "useful", "not_useful", "share", "want_more"):
        raise HTTPException(404)
    s = request.app.state
    s.events = getattr(s, "events", None) or Limiter(60, 20000)
    if s.events.take(client_ip(request)) is None:
        log_event(event=name)


@app.get("/healthz")
async def healthz():
    return {"ok": True}


app.mount("/", StaticFiles(directory=HERE / "static", html=True))
