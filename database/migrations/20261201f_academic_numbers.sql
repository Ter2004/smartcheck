-- 2026-12-01: two-digit numbers for faculties and majors, used in the new student ID
-- YY FF MM NNN (entry year, faculty number, major number, running number), e.g. 660105001.
-- Existing rows are numbered by code in alphabetical order (CoC 01, FHT 02, FIS 03, FTE 04;
-- majors 01, 02... inside each faculty). The admin can change them on the faculties page.
alter table faculties add column if not exists number smallint check (number between 1 and 99);
alter table majors    add column if not exists number smallint check (number between 1 and 99);

with f as (select id, row_number() over (order by lower(code)) as n from faculties)
update faculties set number = f.n from f where faculties.id = f.id and faculties.number is null;

with m as (select id, row_number() over (partition by faculty_id order by lower(code)) as n from majors)
update majors set number = m.n from m where majors.id = m.id and majors.number is null;

alter table faculties alter column number set not null;
alter table majors    alter column number set not null;
alter table faculties add constraint faculties_number_key unique (number);
alter table majors    add constraint majors_faculty_number_key unique (faculty_id, number);
