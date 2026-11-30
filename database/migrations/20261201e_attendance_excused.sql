-- 2026-11-30: teachers can mark a student as on leave (ลา). It counts as attended.
-- Only widens the allowed values; existing rows are unchanged.
alter table attendance drop constraint if exists attendance_status_check;
alter table attendance add constraint attendance_status_check
  check (status in ('present', 'late', 'absent', 'manual', 'excused'));
