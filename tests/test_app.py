import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))
import server  # noqa: E402
from model import SR, WINDOW, BadAudio, Calibration, decode, windows  # noqa: E402


class FakeDetector:
    value, delay = -8.0, 0

    def score(self, y):
        time.sleep(self.delay)
        return self.value


def wav(tmp_path, seconds=5, volume=0.3, name="a.wav", args=()):
    p = tmp_path / name
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=220:duration={seconds}",
                    "-af", f"volume={volume}", *args, str(p)], check=True)
    return p


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA", tmp_path / "data")
    server.app.state.detector = FakeDetector()
    server.app.state.events = None
    with TestClient(server.app) as c:
        yield c


def post(c, body, ip="1.1.1.1", **kw):
    return c.post("/api/check", content=body, headers={"x-vercel-forwarded-for": ip, "cf-connecting-ip": "9.9.9.9"}, **kw)


def test_check_returns_verdict_and_logs_no_personal_data(client, tmp_path):
    r = post(client, wav(tmp_path).read_bytes())
    assert r.status_code == 200 and r.json()["verdict"] == "fake" and r.json()["seconds"] == 5
    log = (tmp_path / "data/events.jsonl").read_text()
    assert '"event": "check"' in log and "1.1.1.1" not in log


@pytest.mark.parametrize("name,args", [("a.mp3", ()), ("a.ogg", ("-c:a", "libopus")), ("a.m4a", ()), ("a.webm", ()),
                                       ("a.amr", ("-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb"))])
def test_decodes_common_formats(tmp_path, name, args):
    assert abs(len(decode(wav(tmp_path, name=name, args=args))) / SR - 5) < 0.2


def test_long_audio_is_cut_to_a_minute(tmp_path):
    assert len(decode(wav(tmp_path, 90))) == 60 * SR


def test_bad_audio_is_explained(client, tmp_path):
    for body in (b"not audio" * 100, wav(tmp_path, 0.4).read_bytes(), wav(tmp_path, volume=0).read_bytes()):
        r = post(client, body)
        assert r.status_code == 422 and len(r.json()["detail"]) > 20
    assert post(client, b"").status_code == 400


def test_playlist_cannot_read_local_files(tmp_path):
    secret = wav(tmp_path, name="secret.wav")
    for text in (f"ffconcat version 1.0\nfile {secret}\n", f"#EXTM3U\n#EXTINF:5,\n{secret}\n#EXT-X-ENDLIST\n"):
        p = tmp_path / "evil"
        p.write_text(text)
        with pytest.raises(BadAudio):
            decode(p)


def test_size_cap_holds_without_content_length(client):
    chunk = b"0" * (1024 * 1024)
    assert post(client, b"0" * (server.MAX_BYTES + 1)).status_code == 413
    assert post(client, (chunk for _ in range(17))).status_code == 413


def test_per_ip_limit(client, tmp_path):
    client.app.state.limiter = server.Limiter(2, 100)
    body = wav(tmp_path).read_bytes()
    assert [post(client, body).status_code for _ in range(3)] == [200, 200, 429]
    assert post(client, body, ip="2.2.2.2").status_code == 200


def test_daily_limit_and_expiry():
    now = [0.0]
    lim = server.Limiter(1, 2, clock=lambda: now[0])
    assert lim.take("a") is None and lim.take("b") is None and "daily" in lim.take("c")
    now[0] = 86401
    assert lim.take("a") is None and len(lim.ips) == 1


def test_queue_cap_then_recovers(client, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "QUEUE_MAX", 2)
    monkeypatch.setattr(FakeDetector, "delay", 0.6)
    body, codes = wav(tmp_path).read_bytes(), []
    ts = [threading.Thread(target=lambda: codes.append(post(client, body).status_code)) for _ in range(5)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert sorted(codes) == [200, 200, 503, 503, 503]
    assert post(client, body).status_code == 200 and client.app.state.jobs == 0


def test_windows():
    assert [len(w) for w in windows(np.ones(SR, np.float32), 4)] == [WINDOW]
    ws = windows(np.arange(60 * SR, dtype=np.float32), 4)
    assert len(ws) == 4 and all(len(w) == WINDOW for w in ws) and ws[-1][-1] > ws[0][-1]
    assert len(windows(np.ones(WINDOW + 10, np.float32), 4)) == 2


def test_calibration_is_monotonic_and_three_way():
    cal = Calibration()
    pcts = [cal(s)[1] for s in np.linspace(-12, 6, 200)]
    assert pcts == sorted(pcts, reverse=True)
    assert [cal(s)[0] for s in (-8, -1, 3)] == ["fake", "unsure", "real"]


def test_events_whitelist_and_page(client):
    assert client.post("/api/event/share").status_code == 204
    assert client.post("/api/event/nope").status_code == 404
    r = client.get("/")
    assert r.status_code == 200 and "2612.23279" in r.text and "default-src 'self'" in r.headers["content-security-policy"]
