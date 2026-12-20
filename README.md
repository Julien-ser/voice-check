# Voice Check

**Is this voice real, or AI?** Upload or record a voice note and get "sounds real", "sounds AI" or "can't tell".

**Try it: https://is-this-voice-real.vercel.app** (free, no sign-up, audio is deleted after the check)

![Voice Check](static/card.png)

This is a web page around [AASIST4](https://arxiv.org/abs/2612.23279), a speech deepfake detector whose code and weights were
public but needed Python to use. It is an independent demo and isn't endorsed by the paper's authors.

## How it works

```mermaid
flowchart LR
    U["Browser<br/>upload or record"] --> V["Vercel<br/>static page"]
    V -->|"/api/*"| T["Cloudflare Tunnel<br/>private endpoint"]
    T --> S["FastAPI<br/>limits and queue"]
    S --> F["ffmpeg<br/>16 kHz mono, max 60 s"]
    F --> M["AASIST4 on CPU<br/>up to 4 windows"]
    M --> C["Calibration table"]
    C --> R["real / AI / can't tell"]
```

- **No GPU.** The 581M-parameter model runs through ONNX Runtime on a home Intel NUC (i5-6260U): about 8 s for a 10 s clip, 2.3 GB of RAM.
- **Uploads are treated as hostile.** ffmpeg only accepts plain audio/video containers and local files, and the service runs in a
  systemd sandbox that hides the rest of the home folder. There are size, hourly, daily and queue limits.
- **Private.** Clips are deleted once scored. The usage log has counts and scores, with no audio, file names or IP addresses.

## Where the "out of 100" figure comes from

The model outputs a raw score, not a probability. [`eval/build_calibration.py`](eval/build_calibration.py) joins the authors' published
scores with public labels for five benchmarks (742,754 clips) and works out how many clips at each score were fake, assuming half of all
clips are fake. 90% or more is "AI", 10% or less is "real", and anything between is "can't tell".

| Benchmark | Real called AI | AI called real |
|---|---:|---:|
| In-the-Wild | 0.08% | 0.36% |
| SONAR | 0.00% | 1.49% |
| DeepVoice | 0.00% | 0.36% |
| VoiceWukong | 0.03% | 0.84% |
| ASVspoof 5 (hardest) | **10.98%** | 0.25% |

## End-to-end test

100 random clips, 50 real and 50 fake, from In-the-Wild and SONAR ([raw results](eval/wild_results.json)):

| Audio | Right | Can't tell | Refused (under 1 s) | Wrong |
|---|---:|---:|---:|---:|
| Original | 96 | 3 | 1 | 0 |
| Voice note (Opus 16 kbps) | 86 | 13 | 1 | 0 |
| Phone call (AMR 12.2 kbps) | 88 | 11 | 1 | 0 |

**Limits of this test:** it is small, both sets also feed the calibration table, and the compression was simulated with ffmpeg.
Real WhatsApp notes and ElevenLabs clips haven't been tested. Treat any result as a hint, never as proof.

## Run it yourself

You need Python 3.12+, ffmpeg, about 3 GB of free RAM and 2.3 GB of disk.

```bash
git clone https://github.com/Julien-ser/voice-check && cd voice-check
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# model weights, from the authors (non-commercial licence)
M=~/.local/share/paper-to-product/aasist4; mkdir -p $M
H=https://huggingface.co/lab260/AASIST4/resolve/6384969251dd481728f815aff38bc26b76b4a545
for f in onnx/aasist4.onnx onnx/aasist4.onnx.data preprocessor_config.json; do curl -fL "$H/$f" -o "$M/$(basename $f)"; done

uvicorn server:app --host 127.0.0.1 --port 5070   # then open http://127.0.0.1:5070
```

Tests use a fake model, so they don't need the weights: `pip install pytest httpx && pytest`.

**Hosting the page separately:** `static/vercel.json` forwards `/api/*` to the server. The address there,
`my-private-endpoint.example.com`, is a placeholder for my private endpoint. Replace it with your own.
[`deploy/voice-check.service`](deploy/voice-check.service) is the sandboxed systemd unit; adjust its paths to your setup.

## Licence and credits

- **This repo's code:** [MIT](LICENSE).
- **The AASIST4 model and code:** by Kirill Borodin and co-authors at [lab260ai](https://github.com/lab260ai/AASIST4),
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The weights aren't included here, and **you can't use them commercially**.
- **Example clips:** the real voice is from [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0, converted to MP3);
  the AI voice was made with [Piper](https://huggingface.co/rhasspy/piper-voices).
