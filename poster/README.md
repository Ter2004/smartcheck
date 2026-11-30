# SmartCheck poster (A1 portrait, English)

- Source: [poster.html](poster.html) · Output: [SmartCheck_poster_A1.pdf](SmartCheck_poster_A1.pdf) (594 × 841 mm, 1 page).
- Look follows the app (`app/static/css/redesign.css`): IBM Plex Sans, action blue `#2D64D2` on white and grey.
  Orange `#EB6834` is used only for roll call in the chart.
- Sections: Motivation, Goal, How a check-in works, System overview, Security and privacy, Results,
  Conclusion and future work, Acknowledgements and references.
- Last rebuilt 2026-11-28. The results now come from the real-user round of 23 November 2026 and match
  the final report (v19, Chapter 4); every number and its source is listed below.
- The previous version (22 Nov, before the real-user round) is in git, commit 64ad550.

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

`assets/psu-logo.png` is the PSU wordmark ("PSU · Prince of Songkla University"), from the owner's
file `Logo-PSU-EH-01-1024x724.png` (2026-11-28). The empty border was cropped off and the
transparent background was filled with white, which is the header colour, so the PDF has no
transparency. It is 1018 × 314 px and printed 100 mm wide, about 260 dpi.

The logo is wide, so the header gives it a 100 mm column and the title is 48.5pt (was 55pt) to stay
on two lines. The emblem used before is kept in `.build/psu-logo_emblem_20261122.png`.

## Still to do (owner)

1. **Official PSU logo:** done on 2026-11-28 (see above). A vector file would be sharper still.
2. **Size and template:** check what the faculty requires (A1 or A0, any template) before printing.
3. **Real-user results:** the round of 23 November 2026 (four students, nine impostor attempts) is
   on the poster since 28 November. A whole-class trial over several weeks is still future work. If one
   is run before printing, update the Results tiles, the estimate chart and the Conclusion with it.
4. **Server set-up changes:** if the set-up changes (GPU mode on, or server output back to a console
   window), the load-test numbers no longer describe it. They were measured with CPU and output to a file.

## Every number on the poster and where it comes from

| Poster claim | Source |
|---|---|
| Roll call: 10 names took 18 s (1.8 s each) | Measured by the project owner. `docs/research/auto-attendance-detection-2026-10-27.md`, line 7 |
| Notification about 1 s after the teacher opens the class | Live test on 2026-11-05/06, 2 phones (OPPO, Redmi) |
| Four students checking in together: 5.4–8.8 s each, mean 6.8 s, all on the first try | Real-user round of 2026-11-23 (class opened 16:07), each student on their own Android phone. Time from the start of the board scan to the stored record, from the server's request log and the phone's timing marks: std7 5.4, std3 5.7, std2 7.3, std1 8.8 s. Final report Table 4-1 (E07) |
| 0 of 9 impostor attempts accepted | Same day: a test course with one student (std3). Three other people tried with their own faces (4 + 3 + 2 attempts); all were rejected at face matching. Final report 4.1.5 (E07) |
| Start times spread over about 6 s | The same round. Final report 4.1.2 |
| 30 at once, slowest answer 4.1 s (worst of 10 rounds, 0 failures) | `docs/perf-loadtest-20261120.md`, "Final runs after Phase 8e + 8f": CPU, N = 30, max 4.06 s. This is the set-up the server runs now (CPU, output to a file). Laptop CPU, LFW photos, no phones. Final report Table 4-2 |
| FRR 0.84 %, FAR < 0.001 % at threshold 0.40 | LFW offline evaluation, 2026-10-07: 6,409 images of public figures, not classroom data. Final report 4.1.6 |
| Code changes every 5 s, accepted for 30 s | Firmware counter step. `FRESH_SECONDS = 30` and `MAX_BEHIND = 6` in `app/services/broadcast_beacon.py` |
| 7 enrolled templates; one account per face | Enrollment v2 (`app/services/enroll_v2.py`, duplicate check `match_face_templates`) |
| Five head poses in an order the server picks at random | `new_challenge()` in `app/services/enroll_v2.py` (24 orders, bound to a nonce). Final report 3.4.6 |
| Enrollment refuses a mask, a hand or thick glasses | Commit ccd862b (face parsing). Thin frames can pass, as noted in `enroll_v2.py` |
| All face data removed in one step if consent is withdrawn | `app/services/biometric_wipe.py`; an administrator runs it from the admin page. Final report 2.5 (E13) |
| On-time window of 5, 10 or 15 minutes; live view every 10 s | `app/templates/teacher/dashboard.html` (choices), `app/templates/teacher/session_view.html` (refresh) |
| "Next" list | The eight items of final report 4.4 |

## Estimate chart ("Time until the whole class is recorded")

This chart is **not** a whole-class measurement. It uses the same formula as the final report
(Section 4.1.4, Figure 4-3):

- Roll call(N) = 1.8 s × N
- SmartCheck(N) = 8.8 s + (slowest server answer with N at once − 1.21 s)
  - 8.8 s is the slowest phone in the 23 November round (std1). It already includes about 1.2 s of
    server time for one student.
  - The slowest answers come from the final CPU load test: max 1.91, 2.15, 3.19 and 4.06 s at
    N = 5, 10, 20 and 30. 1.21 s is the mean for a single check-in in the same test. At N = 4 the
    chart uses the measured 8.8 s.

| Students (N) | 4 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|
| Roll call | 7.2 s | 9.0 s | 18 s | 36 s | 54 s |
| SmartCheck | 8.8 s | 9.5 s | 9.7 s | 10.8 s | 11.7 s |

- **Assumes** that all students start together and that their phones are no slower than those tested.
  On 23 November the four start times were spread over about 6 s, and the last record was stored
  15.1 s after the first scan began.
- **Small classes:** roll call is faster for four students and about equal for five; SmartCheck is
  faster from six. The dashed line marks 6 students. N = 5 is a corner of the line but has no dot,
  because its dots would sit on top of the N = 4 dots.
- **Plot coordinates** (SVG viewBox 1000 × 440): x = 90 + N × 760 / 30, y = 380 − seconds × 356 / 60.
