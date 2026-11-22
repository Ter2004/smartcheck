# SmartCheck poster (A1 portrait, English)

- Source: [poster.html](poster.html) · Output: [SmartCheck_poster_A1.pdf](SmartCheck_poster_A1.pdf) (594 × 841 mm, 1 page).
- Look follows the app (`app/static/css/redesign.css`): IBM Plex Sans, action blue `#2D64D2` on white and grey.
  Orange `#EB6834` is used only for roll call in the chart.
- Sections: Motivation, Goal, How a check-in works, System overview, Security and privacy, Results,
  Conclusion and future work, Acknowledgements and references.
- Last rebuilt 2026-11-22 with the measurements listed below.

## Rebuild

From the project folder:

```
venv\Scripts\python.exe poster\tools\render_screens.py
node poster\tools\shoot_screens.mjs
node poster\tools\render_poster.mjs
```

1. `render_screens.py` renders the app's pages with sample data to `poster\.build\screens\*.html`.
2. `shoot_screens.mjs` screenshots them into `poster\assets\s1-home.png` … `s5-teacher.png`
   (390 × 760 px at 3×).
3. `render_poster.mjs` checks the layout, then writes the PDF and `poster\.build\preview.png`.

- When only `poster.html` changes, the last command is enough.
- `render_poster.mjs` prints the free space at the bottom of every card. It stops without writing the PDF
  if anything does not fit, because the page is fixed to A1 and text that overflows would otherwise
  disappear without warning.
- Needs Google Chrome (set `CHROME` if it is not in `C:\Program Files\Google\Chrome\Application`) and
  Node 22 or newer. No internet is needed. Chrome runs headless, so no window opens.
- `poster/.build/` is a scratch folder and is ignored by git.

## Fonts

IBM Plex Sans 2.0.0 Regular, SemiBold and Bold, as static `woff2` files from IBM
(npm `@ibm/plex-sans`, `fonts/complete/woff2`). They are in `assets/fonts/` together with `license.txt`
(SIL Open Font License 1.1, which allows bundling them).

The poster does not use Google Fonts. Google serves one variable font file, and Chrome writes a
variable font into the PDF as Type 3 glyphs, which some print shops' checks reject. With the static
files, the PDF has three normal embedded fonts.

## Phone screens

- `s1`–`s5` are the app's own pages (student home, the three check-in steps, the teacher's live view)
  in the current design. They are rendered from the real templates by `tools/render_screens.py`.
- Only sample data is used: classes TEST1–TEST3, room TEST-101, and students std1–std10 with fake
  student numbers (0000000001 …). Nothing is read from or written to the database.
- Scripts are removed, and CSS forces one state per screen (scanning, camera, done).
- The camera screen shows a drawn silhouette, not a real face.

## Logo

`assets/psu-logo.png` is the PSU emblem copied from a figure in the project report. It is only
211 × 277 px, about 120 dpi at the 44 mm it is printed at, so it will look soft.

Before printing, replace it with the official file from the faculty. Keep the same file name. Use at
least 520 px wide (300 dpi at 44 mm), or a vector file.

## Still to do (owner)

1. **Official PSU logo** (see above).
2. **Size and template:** check what the faculty requires (A1 or A0, any template) before printing.
3. **Field test:** after the classroom test, update the poster:
   - add the classroom numbers (whole-class time against roll call, first-try success) to Results;
   - check the estimate chart against what was measured, and replace it if needed;
   - rewrite the last two sentences of the Conclusion to say what the test showed.

   The kit and its scripts are in `docs/field-test/kit.html`, `scripts/field_test/pull_results.py`
   and `make_charts.py`.
4. **Server set-up changes:** if the set-up changes (GPU mode on, or server output back to a console
   window), the load-test numbers no longer describe it. They were measured with CPU and output to a file.

## Every number on the poster and where it comes from

| Poster claim | Source |
|---|---|
| Roll call: 10 names took 18 s (1.8 s each) | Measured by the project owner. `docs/research/auto-attendance-detection-2026-10-27.md`, line 7 |
| Notification about 1 s after the teacher opens the class | Live test on 2026-11-05/06, 2 phones (OPPO, Redmi) |
| Board found in 0.7–0.9 s on a fresh app start ("was about 3 s") | Rounds on 2026-11-21: R1 0.93 s, R3 0.66 s (std1, OPPO; the Redmi was not tested). Before Phase 9a, a fresh check-in page took about 3 s (2026-11-19, 5 runs) |
| One student, 5.0–6.2 s from screen open to recorded | The same 3 rounds (R1 6.2 s, R2 5.0 s, R3 5.6 s), from the `[CLIENT_RESULT]` lines in `server-console.log` |
| 5.9–8.7 s from tapping the notification; server part 0.9–1.6 s | The same 3 rounds. `venv\Scripts\python.exe scripts\speed_breakdown.py 2026-11-21` prints all of these |
| 30 at once, slowest answer 4.1 s (worst of 10 rounds, 0 failures) | `docs/perf-loadtest-20261120.md`, "Final runs after Phase 8e + 8f": CPU, N = 30, max 4.06 s. This is the set-up the server runs now (CPU, output to a file). Laptop CPU, LFW photos, no phones |
| GPU: 30 at once 3.3 s instead of 4.0 s | The same table, mean of the slowest answer: CUDA 3.28 s, CPU 3.98 s |
| FRR 0.84 %, FAR < 0.001 % at threshold 0.40 | LFW offline evaluation, 2026-10-07: 6,409 images of public figures, not classroom data |
| Code changes every 5 s, accepted for 30 s | Firmware counter step. `FRESH_SECONDS = 30` and `MAX_BEHIND = 6` in `app/services/broadcast_beacon.py` |
| 7 templates from a 5-pose enrollment; one account per face | Enrollment v2 (`app/services/enroll_v2.py`, duplicate check `match_face_templates`) |
| Enrollment refuses a mask, a hand or thick glasses | Commit ccd862b (face parsing). Thin frames can pass, as noted in `enroll_v2.py` |
| On-time window of 5, 10 or 15 minutes; live view every 10 s | `app/templates/teacher/dashboard.html` (choices), `app/templates/teacher/session_view.html` (refresh) |

## Estimate chart ("Time until the whole class is recorded")

This chart is **not** a classroom measurement. It combines the separate measurements above.

- Roll call(N) = 1.8 s × N
- SmartCheck(N) = 1.0 s (notification) + 7.146 s + the slowest answer with N students at once
  - 7.146 s is the slowest of the 3 phone rounds, from tapping the notification to the photo being
    taken. That is R1: 2.472 s from the tap to the page being ready, plus 4.674 s from the page being
    ready to the capture.
  - The slowest answers come from the final CPU load test: max 1.49, 1.91, 2.15, 3.19 and 4.06 s at
    N = 1, 5, 10, 20 and 30.

| Students (N) | 1 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|
| Roll call | 1.8 s | 9 s | 18 s | 36 s | 54 s |
| SmartCheck | 9.6 s | 10.1 s | 10.3 s | 11.3 s | 12.2 s |

- **Not included:** the time students take to notice the notification and pick up their phones. The
  field test measures it.
- **Small classes:** with very few students, roll call is faster. The lines cross at about 6 students.
- **Plot coordinates** (SVG viewBox 1000 × 440): x = 90 + N × 760 / 30, y = 380 − seconds × 356 / 60.
