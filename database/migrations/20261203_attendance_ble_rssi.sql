-- 20261203_attendance_ble_rssi.sql — signal strength a check-in heard (Phase 26a, 2026-12-03)
--
-- attendance.ble_rssi         the strongest room board's median RSSI in dBm, over the
--                             ~3 s the phone listened after finding the board.
-- attendance.ble_rssi_detail  {"window_ms": 3000, "boards": {"6601A": {"n": 28, "median": -62, "max": -55}, ...}}
-- Recorded only: no check-in is accepted or refused on it yet. The phone measures it,
-- so a modified app could send any number. NULL for code / LINE check-ins, teacher
-- edits and rows from before this column. The teacher's class page shows "6601A · -62".
-- Apply BEFORE restarting the server with the code that writes it (the check-in still
-- records without these columns, but the teacher's live view reads ble_rssi).

ALTER TABLE public.attendance
  ADD COLUMN IF NOT EXISTS ble_rssi smallint,
  ADD COLUMN IF NOT EXISTS ble_rssi_detail jsonb;

-- ── Verification (the last row must read END) ───────────────────────────────
-- SELECT 'column', column_name FROM information_schema.columns
--  WHERE table_name = 'attendance' AND column_name IN ('ble_rssi', 'ble_rssi_detail')
-- UNION ALL SELECT 'END', 'END';
