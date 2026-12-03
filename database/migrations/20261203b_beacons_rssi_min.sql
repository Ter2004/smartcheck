-- Phase 27b (2026-12-03): per-room BLE signal cut-off for check-in, in dBm.
-- NULL = off (the room behaves as before). The admin boards page writes the same
-- value on every board with the same room_name. /api/checkin rejects a board
-- check-in whose strongest-board median (5 s window, reported by the phone) is
-- below it. Apply BEFORE restarting the server with Phase 27b: the check-in
-- session query selects this column.
ALTER TABLE public.beacons ADD COLUMN IF NOT EXISTS rssi_min smallint
  CHECK (rssi_min IS NULL OR rssi_min BETWEEN -100 AND -40);
