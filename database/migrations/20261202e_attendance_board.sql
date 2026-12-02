-- 20261202e_attendance_board.sql — which room board a check-in used (2026-12-02)
--
-- attendance.board_code  the board code (beacons.ble_room_code, e.g. 6601A) whose signed
--                        rolling code the server verified for this check-in. NULL for
--                        teacher edits, code check-ins and rows from before this column.
-- The teacher's class page shows it in place of the face score.
-- Apply BEFORE restarting the server with the code that writes it.

ALTER TABLE public.attendance ADD COLUMN IF NOT EXISTS board_code text;

-- ── Verification (the last row must read END) ───────────────────────────────
-- SELECT 'column', column_name FROM information_schema.columns
--  WHERE table_name = 'attendance' AND column_name = 'board_code'
-- UNION ALL SELECT 'END', 'END';
