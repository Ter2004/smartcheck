-- 2026-11-30: a course can be shared by several majors, also across faculties.
-- courses.major_id stays the main (owning) major; this table holds the extra majors
-- that take the course together. One row per sec, like courses.major_id.
-- Attendance is unaffected: students are enrolled one by one.
create table if not exists course_majors (
  course_id  uuid not null references courses(id) on delete cascade,
  major_id   uuid not null references majors(id)  on delete cascade,
  created_at timestamptz not null default now(),
  primary key (course_id, major_id)
);

create index if not exists course_majors_major_idx on course_majors(major_id);

alter table course_majors enable row level security;
