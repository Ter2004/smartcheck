-- 2026-12-02: teachers sign in as firstname.lastname (thanin.thongdee) instead of
-- faculty number + initials (01SJ). Two teachers with the same first name and
-- different surnames no longer clash; the same full name gets a number
-- (thanin.thongdee2). Stored lower case; login accepts any case.
--
-- The faculty was read from the code's number when a teacher had no major, so
-- it is now stored on the user.

alter table users add column if not exists faculty_id uuid
    references faculties(id) on delete restrict;

-- Faculty of every teacher: from the major, else from the old code's number (01SJ -> faculty 01).
update users u
set faculty_id = m.faculty_id
from majors m
where u.role = 'teacher' and u.faculty_id is null and u.major_id = m.id;

update users u
set faculty_id = f.id
from faculties f
where u.role = 'teacher' and u.faculty_id is null
  and u.teacher_code ~ '^[0-9]{2}[A-Z]{2}[0-9]{0,2}$'
  and f.number = substring(u.teacher_code from 1 for 2)::int;

-- New code format. NOT VALID: the old codes stay until the test teachers are
-- renamed by scripts/teacher_usernames.py; every new or changed code must match.
-- Drop the old check whatever Postgres named it.
do $$
declare c record;
begin
    for c in select conname from pg_constraint
             where conrelid = 'public.users'::regclass and contype = 'c'
               and pg_get_constraintdef(oid) like '%teacher_code%'
    loop
        execute format('alter table public.users drop constraint %I', c.conname);
    end loop;
end $$;
alter table users add constraint users_teacher_code_check
    check (teacher_code ~ '^[a-z]+\.[a-z]+[0-9]{0,2}$' and char_length(teacher_code) <= 60)
    not valid;

notify pgrst, 'reload schema';

-- Verification (the last row must read END):
-- select teacher_code, full_name, faculty_id from users where role = 'teacher'
-- union all select 'END', 'END', null;
