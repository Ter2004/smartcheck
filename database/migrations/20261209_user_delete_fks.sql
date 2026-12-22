-- 2026-12-09: let an admin permanently delete a user of any role.
--
-- Before: deleting a student failed with 409 because consent_logs.user_id had no
-- ON DELETE action in the live database (schema.sql already said CASCADE), and a
-- teacher/admin who had corrected attendance could not be removed (override_by).
--
-- consent_logs.user_id    -> ON DELETE CASCADE  (the rows hold IP and user agent;
--                                                the audit log keeps who was removed)
-- attendance.override_by  -> ON DELETE SET NULL (the attendance row stays; "changed by"
--                                                becomes empty)
-- courses.teacher_id stays RESTRICT: a teacher's courses must get another teacher first,
-- so students' attendance is never deleted with the teacher.
--
-- Apply in the Supabase SQL Editor. Safe to run again.

begin;

alter table public.consent_logs
    drop constraint if exists consent_logs_user_id_fkey,
    add constraint consent_logs_user_id_fkey
        foreign key (user_id) references public.users (id) on delete cascade;

alter table public.attendance
    drop constraint if exists attendance_override_by_fkey,
    add constraint attendance_override_by_fkey
        foreign key (override_by) references public.users (id) on delete set null;

comment on table public.consent_logs is
    'PDPA consent audit trail. Append-only while the user exists; deleted with the user (ON DELETE CASCADE).';

commit;
