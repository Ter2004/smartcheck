# Check-in load test and GPU experiment — 2026-11-20

Measured on the owner's laptop (Ryzen 7 8845HS, RTX 4060 Laptop, Windows 11),
server = `python run.py` (Flask dev server, threaded), public URL = ngrok static
domain, database = Supabase ap-south-1. Client = `scripts/loadtest_checkin.py run`
on the same laptop (so "network" is laptop -> ngrok edge -> laptop, not a phone on
campus Wi-Fi). Faces: public LFW photos as 640x480 JPEG q85 (~23–35 KB) + 3 burst
frames; request body ~99 KB. Every round: proximity (signed board code) + check-in,
real thresholds, real rate limits, attendance rows deleted between rounds.
Test data (30 accounts, course, board) was created and removed again (verified 0 rows left).

## HTTP, N students pressing at once (10 rounds each, 0 failures in every run)

"last done" = the slowest student of a round, from the press to the answer, incl. proximity.

| N | CPU, ngrok->localhost | CPU, ngrok->127.0.0.1 | GPU (det, rec, Fasnet, ONNX on CUDA), ngrok->127.0.0.1 |
|---|---|---|---|
| 1  | 1.31 s (max 1.97) | 1.15 s (max 1.22) | 1.23 s (max 1.43) |
| 5  | 1.73 s (max 2.08) | – | 1.48 s (max 1.85) |
| 10 | 2.31 s (max 2.53) | – | 1.71 s (max 1.98) |
| 20 | 3.76 s (max 3.99) | – | 2.77 s (max 3.52) |
| 30 | 5.16 s (max 5.78) | 5.24 s (max 5.62) | 3.42 s (max 3.72) |

Server time per check-in at N=30 ([REQ] lines, p50 / p95):

| | CPU | GPU |
|---|---|---|
| total | 3.08 / 3.71 s | 1.41 / 1.75 s |
| wait for a face-model slot | 1.42 / 1.84 s | 0.00 / 0.01 s |
| SCRFD | 309 / 382 ms | 35 / 74 ms |
| ArcFace | 110 / 153 ms | 9 / 23 ms |
| 3D-68 (CPU in both) | 66 / 116 ms | 29 / 40 ms |
| Fasnet | 16 / 32 ms | 16 / 50 ms |
| session + course reads (Supabase) | 596 / 932 ms | 429 / 845 ms |
| attendance write (Supabase) | 146 / 211 ms | 134 / 167 ms |

Server RSS after the CPU runs: 1.09 GB (peak 1.16 GB); GPU process 1.63 GB (peak 1.70 GB).

## In-process face pipeline only (scripts/bench_face_concurrency.py, 640x480 frame)

| | 1 request | 30 at once, last done | throughput |
|---|---|---|---|
| CPU | 233 ms | 3.81 s | 7.9 /s |
| GPU, SCRFD only | 124 ms | 1.94 s | 15.5 /s |
| GPU, all five models | 73 ms | 0.90 s | 33.3 /s |

Note: the bench's default image (test_images/real_01_sharp_face1.jpg) is 2048x1152,
not a phone frame; pass a 640x480 image for numbers comparable with the phone.

## Accuracy checks (scripts/regress_face_pipeline.py, 133 images)

- Check-in without 3D-68 (pose is not used at check-in): 0 decision changes, similarity identical.
- GPU vs CPU: 0 accept/reject changes; similarity within 0.0034, spoof score within 0.0016;
  **3D-68 head pose differs by up to 2.4 degrees** (used by enrollment pose checks), so 3D-68
  stays on CPU unless enrollment is re-validated on GPU.
- Fasnet + ONNX anti-spoof inside the inference gate: no change in 30-at-once time (6.47 vs 6.53 s
  on the large bench image); left as is.

## GPU pitfalls found (both silently fall back to CPU)

1. cuDNN 9 (pip `nvidia-cudnn-cu12`) loads `cudnn_engines_*64_9.dll` by name: every
   `site-packages/nvidia/*/bin` folder must be on PATH. Otherwise the first Conv fails and
   onnxruntime prints "Falling back to ['CPUExecutionProvider'] and retrying".
2. insightface `prepare(ctx_id=-1)` (face_engine) calls `session.set_providers(['CPUExecutionProvider'])`
   on every model, undoing a CUDA placement. A GPU mode needs `ctx_id=0` for the CUDA models.

The GPU runs above used an experiment launcher outside the app code (separate venv
`.build/venv-gpu`, onnxruntime-gpu 1.24.4 + CUDA 12.9 / cuDNN 9.28 wheels). Phase 8f then
added the GPU mode to the app itself (below).

## Final runs after Phase 8e + 8f (app code, server output to a file, ngrok -> 127.0.0.1)

Phase 8e: check-in no longer runs 3D-68 (head pose is not used at check-in).
Phase 8f: `FACE_ORT_DEVICE=cuda` in .env puts SCRFD, ArcFace, Fasnet and the ONNX anti-spoof
on the GPU (3D-68 stays on CPU); the server refuses to start if any of them lands on CPU.
Default is `cpu`. Needs `requirements-gpu.txt` installed in the venv.

10 rounds each, 0 failures:

| N | CPU (default) last done mean / max | CUDA last done mean / max |
|---|---|---|
| 1  | 1.21 / 1.49 s | 1.42 / 1.69 s |
| 5  | 1.66 / 1.91 s | 1.83 / 2.30 s |
| 10 | 2.00 / 2.15 s | 1.74 / 1.92 s |
| 20 | 3.00 / 3.19 s | 2.57 / 3.73 s |
| 30 | 3.98 / 4.06 s | 3.28 / 3.39 s |

Server time at N=30, p50: CPU 2.16 s (wait for a model slot 0.88 s, SCRFD 259 ms, ArcFace 97 ms,
session + course reads 477 ms, attendance write 134 ms); CUDA 1.36 s (session reads 454 ms).
A single student is ~0.2 s slower on CUDA; the GPU only pays off with ~10 or more at once.

Effect of 3D-68 alone (CPU, file output, N=30, 5 rounds): with 3D-68 4.49 / 5.01 s,
without 3.98 / 4.06 s, so about 0.5 s for the slowest student.

Effect of the server's output (both with 3D-68, CPU, ngrok -> 127.0.0.1, N=30): console
window (start-smartcheck.cmd as it is today) 5.24 / 5.62 s over 10 rounds, output to a file
4.49 / 5.01 s over 5 rounds, so roughly 0.7 s. The final console run without 3D-68 froze
(next section) and has no numbers.

## Server freeze with the console window (found during these tests)

Twice the server stopped answering completely while printing to its console window (once at
N=1, once at the start of N=30). `py-spy dump` both times: one thread inside
`logging.StreamHandler.emit` writing to the console, holding the logging lock, and every request
thread waiting for that lock. Windows blocks console writes while a console window is paused, for example
by a mouse selection (QuickEdit); what paused it here was not confirmed. With output redirected
to a file the server never froze (600+ requests). Until the launcher is changed: do not click
inside the server window during a class; if its title starts with "Select", press Esc.
