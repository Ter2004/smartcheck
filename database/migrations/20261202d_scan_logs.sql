-- 20261202d_scan_logs.sql — every time the app looks for the room board (Phase 23, 2026-12-02)
--
-- scan_logs  one row per scan the student app reports:
--   source  push       the phone heard the class-open notification and listened for 4 s (app closed)
--           dashboard  the student opened the app; the home page listens in the background
--           checkin    the check-in page looked for the board
--   result  found / prescan / not_found / wrong_room / bluetooth_off / location_off / denied / error
--   ms      how long it took to get that result
-- Only the outcome is kept, never a location. Kept for the whole term (owner, 2026-12-02).
-- Server-only (service key), like push_devices.

CREATE TABLE IF NOT EXISTS public.scan_logs (
    id          bigserial   PRIMARY KEY,
    user_id     uuid        NOT NULL REFERENCES public.users (id) ON DELETE CASCADE,
    session_id  uuid        REFERENCES public.sessions (id) ON DELETE SET NULL,
    source      text        NOT NULL CHECK (source IN ('push', 'dashboard', 'checkin')),
    result      text        NOT NULL,
    ms          integer,
    detail      jsonb,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_scan_logs_created ON public.scan_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scan_logs_user ON public.scan_logs (user_id, created_at DESC);

ALTER TABLE public.scan_logs ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.scan_logs FROM PUBLIC, anon, authenticated;

-- ── Verification (the last row must read END) ───────────────────────────────
-- SELECT 'table', table_name FROM information_schema.tables WHERE table_name = 'scan_logs'
-- UNION ALL SELECT 'rls', relrowsecurity::text FROM pg_class WHERE relname = 'scan_logs'
-- UNION ALL SELECT 'END', 'END';
