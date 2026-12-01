-- 2026-12-02: teachers sign in with a teacher code instead of an email.
-- Code = major number (2 digits) + initials of the English first and last name,
-- e.g. 05SJ = major 05, Somchai Jaidee; a clash gets a number after it (05SJ2).
-- Stored upper case; login accepts either case.
-- name_en keeps the English name the code was made from.
alter table users add column if not exists teacher_code text
    check (teacher_code ~ '^[0-9]{2}[A-Z]{2}[0-9]{0,2}$');
alter table users add column if not exists name_en text
    check (char_length(name_en) <= 100);

create unique index if not exists users_teacher_code_key on users (teacher_code);
