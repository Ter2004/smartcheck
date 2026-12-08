# SmartCheck poster (A0 portrait, English, academic layout)

- Source: [poster.html](poster.html) · Output: [SmartCheck_poster_A0.pdf](SmartCheck_poster_A0.pdf) (841 × 1189 mm, 1 page).
  A0 like the College of Computing example poster (`Downloads/example-poster.pdf`, 841 × 1189 mm).
- Sections: Abstract, 1 Introduction, 2 System design, 3 Verification method, 4 Experimental setup
  (room plan, set-up and protocol tables), 5 Results (results table, Fig. 4–7), 6 Discussion and limitations,
  7 Conclusion and future work, References.
- Built 2026-12-07 from the 5-person classroom test of 7 December 2026 in room COC401 ("6601" in the
  database). These numbers are newer than the final report (v19), which still has 23 November.
- The A1 version is kept: [poster_A1.html](poster_A1.html) → [SmartCheck_poster_A1.pdf](SmartCheck_poster_A1.pdf)
  (same 7 Dec numbers, shorter). Older copies: `.build/poster_20261128.html` and `.pdf` (23 Nov results);
  22 Nov in git, commit 64ad550.
- Look follows the app (`app/static/css/redesign.css`): IBM Plex Sans, action blue `#2D64D2` on white and grey;
  orange `#EB6834` for roll call, rejected attempts and the boards.

## Rebuild

From the project folder:

```
venv\Scripts\python.exe poster	oolsender_screens.py      (phone screens; only if the app pages changed)
node poster	ools\shoot_screens.mjs
venv\Scripts\python.exe poster	ools\make_figures.py        (Fig. 3-6 from the 7 Dec logs)
node poster	oolsender_poster.mjs                         (A0: poster.html -> SmartCheck_poster_A0.pdf)
node poster	oolsender_poster.mjs poster_A1.html          (A1)
```

- `make_figures.py` reads `field-test-20261207/*.log` and `instance/signal_survey.jsonl`, draws the room
  plan (Fig. 3), the stage bar (Fig. 4), the signal strip plot (Fig. 5) and the face-score plot (Fig. 6),
  and writes them into `poster.html` between `<!-- FIG:name -->` markers. It prints every number the text
  quotes. Edit the script, not the SVG in the page. `instance/` is not in git, so the plan needs the
  survey file of 7 Dec (newest CPH2339 rows with doors closed).
- `render_poster.mjs` takes the paper size from the page's `@page` rule, prints the free space at the bottom
  of every card and stops without writing the PDF if anything does not fit.
- Needs Google Chrome (set `CHROME` if it is not in `C:\Program Files\Google\Chrome\Application`) and
  Node 22 or newer. No internet is needed. `poster/.build/` is a scratch folder and is ignored by git.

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
| 25 check-ins from the seats, all recorded; mean 7.3 s (median 6.9), 6.4–11.4 s | 7 Dec 2026, 15:19–15:25, 5 students on their own Android phones, 5 rounds changing seats. Time = phone's `attendance_result − ble_scan_start` per check-in. Log `field-test-20261207/test1-server-console.log`. One student first had Bluetooth off in round 1 and passed on the retry; one extra repeat check-in (15:20:18, test-repeat mode) is not counted. The A1 poster said 7.2 s on 7 Dec at first: that mean wrongly included the repeat |
| Five students: whole round 7.5–17.5 s vs roll call 11 s | Rounds 2–5 of the same test (round 1 had a student with Bluetooth off): first scan start (time of the phone's result line − check-in time) to the last result, 17.5, 12.0, 11.8 and 7.5 s (1-s log resolution; `make_figures.py`). Roll call of the same five names: 11 s, timed by the owner the same evening |
| 0 of 33 impostor attempts accepted | 7 Dec 15:31–15:37 (`test3-face-swap-server-console.log`): 22 rejected at face match (scores 0.01–0.29), 2 rejected by anti-spoofing; one accepted attempt (0.72) was the account owner herself and is not counted. 23 Nov: 0 of 9. Owners' scores on 7 Dec: 0.46–0.83 |
| Corridor 0 of 14; open doorways 10 of 28 accepted | 7 Dec 15:27–15:31 (`test2-outside-C6-O1-O2-server-console.log`): C6 0/14 (13 on the server, 1 stopped on the phone; first written as 0/15 by mistake), O1 2/16, O2 8/12, cut −77 dBm at the time. Signal surveys (12-04, 12-07) show the doorways as strong as the weakest seats. The cut was later set to −74 (two check-ins at C6 rejected); doorways were not re-tested with check-ins |
| RSSI cut-off per board | `beacons.rssi_min`, gate in `app/routes/api_checkin.py` (median vs cut, 6 dB uncertain band) |
| 30 at once, slowest answer 4.1 s (worst of 10 rounds, 0 failures) | `docs/perf-loadtest-20261120.md`, "Final runs after Phase 8e + 8f": CPU, N = 30, max 4.06 s. This is the set-up the server runs now (CPU, output to a file). Laptop CPU, LFW photos, no phones. Final report Table 4-2 |
| FRR 0.84 %, FAR < 0.001 % at threshold 0.40 | LFW offline evaluation, 2026-10-07: 6,409 images of public figures, not classroom data. Final report 4.1.6 |
| Code changes every 5 s, accepted within 12 s of its first sighting and ≤ 2 steps behind the board's clock | Firmware counter step. `FRESH_SECONDS = 12`, `MAX_BEHIND = 2` and the board-clock anchor in `app/services/broadcast_beacon.py` (changed on 12-01; the 11-28 poster still said 30 s) |
| 7 enrolled templates; one account per face | Enrollment v2 (`app/services/enroll_v2.py`, duplicate check `match_face_templates`) |
| Five head poses in an order the server picks at random | `new_challenge()` in `app/services/enroll_v2.py` (24 orders, bound to a nonce). Final report 3.4.6 |
| Enrollment refuses a mask, a hand or thick glasses | Commit ccd862b (face parsing). Thin frames can pass, as noted in `enroll_v2.py` |
| All face data removed in one step if consent is withdrawn | `app/services/biometric_wipe.py`; an administrator runs it from the admin page. Final report 2.5 (E13) |
| On-time window of 5, 10 or 15 minutes; live view every 10 s | `app/templates/teacher/dashboard.html` (choices), `app/templates/teacher/session_view.html` (refresh) |
| "Next" list | "Telling the doorway from the room" (7 Dec result) plus the eight items of final report 4.4 |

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

## A0 figures and tables (7 Dec 2026)

| Item | Source |
|---|---|
| Fig. 3 room plan | Plan coordinates of the survey page (`app/services/signal_survey.py`, `room-6601.jpg`); board A at the back wall 1.98 m, B on the window wall. Values: median RSSI of board A, 30 s per point, doors closed, OPPO CPH2339, survey 18:34–18:58 after re-mounting A. Corridor C3/C6/C10 are off the plan. Z Flip (19:07–19:09, not on the plan): seat 6 −50, O1 −71, O2 −58, C6 −78 |
| Fig. 4 stages | Phone timing marks of the 25 seat check-ins: `ble_scan_start→ble_token_found→first_face→capture_complete→upload_start→attendance_result`, means 0.4 / 1.7 / 2.2 / 1.5 / 1.5 s; server time 1.2 s. "encode + signal" = encoding the photos and waiting for the RSSI report (`checkin_flow.js`) |
| Fig. 5 signal | Median RSSI of board A in each server attempt ([RSSI] lines) plus the 1 phone-side "outside", grouped by the owner's times; cut −77, outside below −83 (cut − 6 dB, `RSSI_UNCERTAIN_DB`) |
| Fig. 6 face | [FACE] best score: own faces = accepted attempts in T1/T2 (35), others = rejected face-swap attempts (22); threshold `ARCFACE_MATCH_THRESHOLD=0.40` |
| Algorithm 1 | `_rssi_state()` in `app/routes/api_checkin.py`: ≥ 4 samples, median vs cut, 6 dB uncertain band, one automatic 5 s re-listen in `checkin_flow.js` |
| Spoof weights | `face_service.py`: fasnet 0.70, onnx 0.10, `SPOOF_DECISION_THRESHOLD = 0.50` |
| TX +9 dBm | Firmware default (`smartcheck_broadcast.ino`) and the survey rows' `tx_dbm` |
| Doorway still above −74 after re-mounting | Survey: O1 −69.5, O2 −67 (CPH2339), O2 −58 (Z Flip). No check-ins were tried at the doors after the change |
| Fig. 7 measured points | Rounds as above; roll call 11 s timed by the owner |
