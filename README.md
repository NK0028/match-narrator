# Match Narrator — football video → AI commentary

A system that watches football match video, **spots key events with timestamps**, attaches
**team and player context**, and generates **grounded natural-language commentary** that is
**voiced and played in sync** with the clip.

```
match video ─► frames/features ─► ACTION SPOTTING ─► detect+track+tag players ─► STRUCTURED EVENTS ─► commentary ─► TTS ─► web player
              (SoccerNet 2 fps     (NetVLAD++,        (YOLO11 + ByteTrack,         {"event":"goal",       (templates +   (say /     (React, synced
               ResNet-PCA512)       17 classes+team)   k-means jersey colours)      "timestamp":"67:12",   guarded LLM)   espeak)    captions+audio)
                                                                                    "team":"white", ...}
            └──────────────── computer vision ────────────────┘                     └────── language & audio ──────┘
```

**Demo video:** [`docs/demo.mp4`](docs/demo.mp4) — 90 s of a SoccerNet test match narrated from the spotter's predictions.

The JSON event list is the hinge: the language side **never sees pixels**, only facts. That keeps
the system debuggable, the LLM swappable, and — measured below — the hallucination rate near zero.

**Results**: see the [summary](#results-summary) below; full tables in [`eval/REPORT.md`](eval/REPORT.md).

---

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cd web && npm ci && npm run build && cd ..
uvicorn server.app:app --port 8000      # open http://localhost:8000
```

The repo ships a trained spotter (`models/spotter.pt`, 2.8 MB) and three demo clips in
`web/public/demo/`, so the app works without downloading any data.

## Reproduce everything (8-week plan, end to end)

| Week | Step | Command |
|---|---|---|
| 1 | Download SoccerNet labels + precomputed features (no NDA needed) | `python scripts/download_soccernet.py --splits train valid test` |
| 2 | Train the NetVLAD++ spotter on features | `python -m commentator.spotting.train --epochs 40` |
| 2 | Official average-mAP (tight + loose, per class) | `python -m commentator.spotting.evaluate --split test` |
| 3 | Context layer on a raw clip (YOLO + ByteTrack + jersey k-means) | `python -m commentator.pipeline video clip.mp4` |
| 4–5 | Commentary + voice for a SoccerNet window | `python -m commentator.pipeline soccernet "<game>" --half 1 --start 0 --end 600` |
| 6 | Web app | `uvicorn server.app:app` (+ `npm run dev` in `web/` for hot reload) |
| 7 | Tune per-class narration thresholds on valid | `python eval/tune_thresholds.py` |
| 8 | System evaluation + report | `python eval/run_eval.py && python eval/make_report.py` |
| 8 | Rebuild demo clips | `python scripts/build_demo.py` |

Tests: `pytest -q`.

## How it works

### 1. Action spotting — `commentator/spotting/`
- **Input**: SoccerNet's 2 fps ResNet-152 + PCA-512 features (raw video is never decoded for spotting).
- **Model**: NetVLAD++ (Giancola & Ghanem 2021): a 15 s window around each frame is split into
  *before* and *after* halves, each pooled by its own NetVLAD (32 clusters), concatenated, then
  a 17-way sigmoid head (SoccerNet classes) plus a 3-way **team head** (home / away / n.a.).
- **Training**: Gaussian soft targets peaking at the event frame (σ = 1.5 s) for tight temporal
  precision; positives = every event (jittered ±2 s) + 2× random negatives per epoch;
  inverse-frequency `pos_weight` (capped at 20) against class imbalance; early stopping on valid.
- **Inference**: dense sliding window + per-class temporal NMS → SoccerNet-format predictions →
  per-class thresholds (tuned on valid, precision-weighted) → `Event` objects.

### 2. Context — `commentator/context/`
Run **only on short windows around spotted events** (−1.5 s / +0.5 s), never a full match.
- `detect.py`: YOLO11 persons + ball with ByteTrack IDs; a histogram jump detects camera cuts and
  resets the tracker, so `player_N` tags are honest *per-shot* identities.
- `teams.py`: torso crops with grass masked out → Lab colour → k-means (k = 2) → readable kit names
  ("white", "red"); far-from-both-clusters players (referee, keepers) are left untagged rather than guessed.
- `tagging.py`: for ball events, the player nearest the ball is the subject; optional jersey-number OCR
  (`pip install easyocr`) maps `#7` → roster name when the number is readable.

### 3. Commentary — `commentator/generation/`
- `generator.py`: de-duplicates nearby same-type spots, drops redundant lines (shot right before a
  goal, kick-off after a goal), keeps lines from talking over each other, and anchors each line to its
  event time with a small lag (goals land 0.6 s after the ball hits the net).
- `templates.py`: the **fast path** — several variants per event type (English + Urdu), zero latency,
  cannot hallucinate.
- `llm.py`: optional **colour** on big moments only (goals, shots, cards, penalties) via Claude
  (`COMMENTARY_MODEL`, default `claude-opus-5-5`, low effort, server-side refusal fallback). The prompt
  contains only the event JSON and the previous three events.
- `guard.py`: every LLM line is checked against its event facts (event-type keywords, invented numbers,
  unlicensed proper names); a failing line is replaced by the template. The same checker measures the
  hallucination rate offline.

### 4. Voice — `commentator/tts/engine.py`
macOS `say`, `espeak-ng` (Docker/Linux), pyttsx3 or Coqui TTS. Excitement (from event importance)
raises speaking rate/pitch for goals. Lines are voiced individually, re-timed so speech never overlaps,
mixed into one track at their event times, encoded to AAC, and optionally muxed over the ducked original audio.

### 5. App — `server/` + `web/`
- FastAPI: `GET /api/clips`, `GET /api/clips/{id}`, `POST /api/process` (upload a clip, optional events
  JSON), `GET /api/jobs/{id}`, and `POST /api/commentary` (the language half alone: events in, timed lines out).
- React: video with caption overlay and a commentary audio track locked to the video clock, a
  spotted-vs-ground-truth event timeline (click to seek), live stats (score, shots, corners, cards),
  the commentary feed (template vs LLM badges, confidence), and the raw event JSON the LLM sees.
- The build also works as a **static site**: without a backend it reads `demo/index.json`.

### 6. Live mode — `commentator/live/` (continuous commentary on an uploaded match)
Open the app with the backend running, choose **● Live commentary**, pick a match video and press **Go live**.
The video plays straight from your disk after a 10 s buffer while the server analyses ahead of it and
streams lines over server-sent events, like a broadcast delay. If playback catches up, it pauses with
"buffering commentary".
- `analyzer.py`: YOLO + ByteTrack at 5 fps over the whole video. It names the kits by jersey-colour k-means,
  takes the player nearest the ball as the holder, classifies each frame as a wide or close-up view, and
  measures camera pan by phase correlation.
- `audio.py`: crowd loudness z-scored against a rolling 60 s baseline. Roars become big moments, and any goal
  the spotter claims must be confirmed by one.
- `moments.py`: a hysteresis state machine (a holder must persist 0.6 s, so detector flicker never becomes a
  pass). It emits pass, turnover, possession, carry, attack, roar and close-up moments, plus running stats
  (possession %, passes, pass chains).
- `director.py`: one line every ~3–6 s. Big moments pre-empt, moments older than 3 s are dropped (live
  commentary never narrates the past), and silences over 5 s get a stats line. Claude (`COMMENTARY_LIVE_MODEL`,
  default `claude-haiku-5-5`) writes each line asynchronously against a 3 s deadline. A line that is late, too
  long or fails the grounding guard is replaced by a template.
- `session.py` + `/api/live`, `/api/live/{id}/stream`: the worker thread and the SSE stream. The stream replays
  from `?since=`, so a dropped connection resumes. The page keeps the session in its URL (`#live/<id>`): after a
  reload it replays the lines, streams the uploaded file back from `/api/live/{id}/video` and offers to resume
  where you left off. A finished session is saved as a normal clip.
- The browser speaks the lines with the Web Speech API and ducks the match audio under the voice.

**Measured** on an 11.7-minute 1080p broadcast highlights clip (templates only, Apple M1 Pro), using
`eval/live_metrics.json`:

| | |
|---|---|
| Analysis speed (YOLO11n at 1280 px, 4 fps) | **1.5× real time**; the 10 s buffer is ready ~9 s after upload |
| Lines per minute / speech coverage | 10.2 / 36% |
| Silence between lines: median / p95 / max | 4.3 s / 5.3 s / **5.4 s** |
| Overlapping lines | 0 |
| Ball found in wide frames / ball holder found | 55% / 17% |
| Kits named | red vs white (correct) |

Honest reading: highlights cut every few seconds, so tracked passes are rare and much of the talk is
state-of-play and camera filler rather than pass-by-pass calls. Possession % is a rough tracker estimate.
YOLO's input size mattered most: at 640 px the ball is found in about 5% of wide frames.

Measure it on your own clip: `python eval/live_eval.py match.mp4`. It writes `eval/live_metrics.json` (speed,
speech coverage, gaps, Claude latency, ball-detection rate) and a 30-line `eval/live_spotcheck.csv`.

#### Using the video's own commentary (names, goals, score)
The tracker can't tell who a player is or that a goal went in, but a broadcast's own commentary says so.
When the video has a commentary track, `commentator/live/broadcast.py` transcribes it on the Mac
(`mlx-whisper`, whisper-small, about 17× real time, kept 45 s ahead of the analysis) and pulls out, with plain rules:
- teams, and which tracked kit belongs to which team
- player names, with Whisper's spellings grouped
- goals, with scorer, team and running score
- goals overturned on review
- saves, near misses, cards, corners, injuries, full time
- "player on the ball" when the commentator calls a name

Our commentator says these facts **in its own words**: a line is rejected if it repeats four words in a row from
the broadcaster. Every line still has to pass the grounding guard. The transcript stays on the machine
(`outputs/`, git-ignored).

On the same 11.7-minute highlights clip, templates only:

| | before | with the commentary track |
|---|---|---|
| Goals called (of 5, plus 1 ruled out) | 0 | **5 + the disallowed one**, scorer named in 4 of 5 (the 5th was an own goal the commentator didn't name) |
| Running score / final score | none | correct throughout, 5-0 at full time |
| Lines naming a player | 0% | 21.5% |
| Generic camera / "state of play" filler | 60% of lines | 28.5% |
| Silence between lines: p95 / max | 5.3 s / 5.4 s | 5.3 s / 5.6 s |
| Overlapping lines | 0 | 0 |
| Analysis speed | 1.5× real time | 1.8× real time |

Limits:
- It needs a commentary track in English: a clean feed or crowd-only audio gives no names.
- Names are spelt the way Whisper hears them ("Rafael Leal" for Leão).
- The rules are tuned on English TV commentary and on one clip plus synthetic tests, so expect misses on other
  commentary styles.
- Once real team names are known, the tracker's possession % is no longer spoken, because it has never been
  checked against real data.

Live-mode limits:
- With no pitch homography, direction is screen-relative ("play swings left"), not pitch zones.
- Possession is a nearest-player heuristic that gets noisy when the ball is hidden or tiny, and in highlights full of cuts.
- Sessions live in server memory: restarting the server ends them (finished ones remain as clips). One live
  session runs at a time.
- Kits are named by colour, and player names would need readable numbers plus a roster.
- The raw-video spotter is opt-in (`LIVE_SPOTTER=1`, plus SoccerNet's `pca_512_TF2.pkl` / `average_512_TF2.pkl`
  in `models/`), because torchvision features differ from SoccerNet's.

## Data & licensing
- SoccerNet labels/features are public; raw broadcast videos need the SoccerNet NDA and are **not used
  or redistributed**. Demo clips are a **synthetic top-down match view** (`scripts/render_demo_clip.py`):
  player motion is synthetic, the ball is scripted to ground-truth event locations, the clock is the real
  match clock. The **commentary comes from the trained spotter's predictions** on that match's real
  features, and the timeline shows both prediction and truth so you can see the misses.
- For your own footage, use clips you recorded or have permission to use.

## Environment variables
| Var | Default | |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | enables the LLM colour path |
| `COMMENTARY_MODEL` | `claude-opus-5-5` | Claude model for colour lines |
| `COMMENTARY_LLM` | `auto` | `off` forces templates |
| `TTS_BACKEND` | `auto` | `say` / `espeak` / `pyttsx3` / `coqui` / `none` |
| `YOLO_WEIGHTS` | `yolo11n.pt` | detector weights |
| `ALLOW_UPLOADS`, `MAX_UPLOAD_MB` | `1`, `4096` | upload / live endpoint controls (lower the limit when hosting) |
| `COMMENTARY_LIVE_MODEL` | `claude-haiku-5-5` | Claude model for live play-by-play lines |
| `YOLO_IMGSZ` | `1280` in live mode (`640` elsewhere) | detector input size; at 640 the ball is found in ~5% of wide 1080p frames |
| `LIVE_SAMPLE_FPS` | `4` | frames analysed per second in live mode |
| `LIVE_TRANSCRIBE` | `1` | `0` ignores the video's own commentary track |
| `WHISPER_MODEL` | `mlx-community/whisper-small-mlx` | speech model for that transcript |
| `LIVE_SPOTTER` | unset | `1` runs the SoccerNet spotter on raw video in live mode (needs the PCA files) |

## Known limitations (v1 scope)
- Player identity is per-shot only; cross-cut re-identification (SoccerNet Re-ID) is a stretch goal.
- Spotting on raw uploads uses torchvision ResNet-152 features, which differ from SoccerNet's TF2
  features — treat it as experimental, or supply an events JSON.
- Team on SoccerNet windows comes from the spotter's team head (home/away), not jersey colours.
- No fouls/offside judgement or tactics. Live mode streams an uploaded file with a short delay; it does not ingest a broadcast feed.

## Results summary

Measured on **50 SoccerNet-v2 test games** (unseen in training); spotter trained on 61 of 300 train games.
Full tables and failure cases: [`eval/REPORT.md`](eval/REPORT.md).

| | |
|---|---|
| Spotting average-mAP, loose / tight (official SoccerNet eval) | **41.8 / 23.1** |
| Per-class loose mAP: corner / goal / substitution / yellow card | 73.9 / 49.8 / 64.6 / 33.5 |
| Narrated-event precision / recall (±10 s) | 70.6% / 33.8% |
| **Linguistic hallucination rate** (line not grounded in its event JSON) | **0.0%** |
| System hallucination rate (line about an event that didn't happen — spotter false positives) | 27.2% |
| Spotter: params / size / full 45-min half on M1 Pro | 720,980 / 2.75 MB / 0.65 s |

Honest notes: published NetVLAD++ reaches 53.4 loose mAP with all 300 training games — this run used
~20% of them. The spotter's home/away team head scored ≈ chance (54%), so commentary on
SoccerNet windows is deliberately team-neutral rather than guessing a side. The LLM colour path is
implemented and unit-tested but wasn't measured here (no API key on the build machine).

## Deployment

**Live demo (static):** https://match-narrator.netlify.app (Netlify) · mirror: https://huggingface.co/spaces/nk8560/match-narrator — plays the three demo clips; uploads need the Docker backend.

**Netlify** builds `web/` from [`netlify.toml`](netlify.toml) (`npm ci && npm run build`, publish `web/dist`). Connect the repo in Netlify, or deploy by hand with `netlify deploy --prod` from the repo root.

> Hugging Face Docker Spaces now require a PRO plan, so the public demo is a free *static* Space built from `web/dist/`.

**Hugging Face Space (full app, uploads included)** — HF builds the `Dockerfile` remotely:
```bash
scripts/deploy_hf_space.sh <hf-user>/match-narrator public
```
Optionally add an `ANTHROPIC_API_KEY` secret in the Space settings to enable LLM colour lines.

**Any Docker host**: `docker build -t match-narrator . && docker run -p 7860:7860 match-narrator`.

**Static demo only** (no uploads): `cd web && npm run build` and host `web/dist/` anywhere.

## Repository layout
```
commentator/   schema.py · pipeline.py · textmetrics.py
  spotting/    data.py model.py train.py infer.py evaluate.py features.py
  context/     detect.py teams.py tagging.py
  live/        analyzer.py audio.py moments.py director.py session.py
  generation/  templates.py llm.py guard.py generator.py
  tts/         engine.py
server/app.py  FastAPI
web/           React + Vite player
eval/          tune_thresholds.py run_eval.py make_report.py live_eval.py REPORT.md + metric JSONs
scripts/       download_soccernet.py render_demo_clip.py build_demo.py
models/        spotter.pt thresholds.json
```
