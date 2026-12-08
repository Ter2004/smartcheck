-- Phase 35 (2026-12-08): drop the old row-level-security policies.
--
-- The app reads and writes every table with the service key, which skips RLS, and
-- anon/authenticated have no table privileges (checked 2026-12-08), so these policies
-- do nothing today. They are dangerous if a privilege is ever granted back:
--   beacons_select (true)        anyone could read every board key (ble_secret)
--   users_update_self            a student could set their own role to admin
--   attendance_insert            a student could add their own check-in row, no face
-- With RLS still on and no policy, a table refuses every non-service request, like the
-- 11 tables that already have none. Safe to apply while the server runs.

DROP POLICY IF EXISTS attendance_insert ON public.attendance;
DROP POLICY IF EXISTS attendance_select ON public.attendance;
DROP POLICY IF EXISTS attendance_update ON public.attendance;
DROP POLICY IF EXISTS audit_admin_read ON public.audit_logs;
DROP POLICY IF EXISTS beacons_modify ON public.beacons;
DROP POLICY IF EXISTS beacons_select ON public.beacons;
DROP POLICY IF EXISTS "Users can view own consent" ON public.consent_logs;
DROP POLICY IF EXISTS enrollments_modify ON public.course_enrollments;
DROP POLICY IF EXISTS enrollments_select ON public.course_enrollments;
DROP POLICY IF EXISTS courses_modify ON public.courses;
DROP POLICY IF EXISTS courses_select ON public.courses;
DROP POLICY IF EXISTS sessions_modify ON public.sessions;
DROP POLICY IF EXISTS sessions_select ON public.sessions;
DROP POLICY IF EXISTS biometrics_insert ON public.student_biometrics;
DROP POLICY IF EXISTS biometrics_select ON public.student_biometrics;
DROP POLICY IF EXISTS biometrics_update ON public.student_biometrics;
DROP POLICY IF EXISTS users_select ON public.users;
DROP POLICY IF EXISTS users_update_self ON public.users;

-- Check afterwards (both should return no rows):
--   SELECT tablename, policyname FROM pg_policies WHERE schemaname = 'public';
--   SELECT relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
--    WHERE n.nspname = 'public' AND c.relkind = 'r' AND NOT c.relrowsecurity;
