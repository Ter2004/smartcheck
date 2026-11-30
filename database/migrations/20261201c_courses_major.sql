-- 2026-11-30: each course belongs to one major (its faculty follows from the major).
-- The owner chose to put every existing course (TEST1-7, SYNTEST, 977-111) under CoC · DE
-- instead of deleting them, which keeps the 23 Nov real-user attendance.
alter table courses add column if not exists major_id uuid references majors(id) on delete set null;

update courses set major_id = (
  select m.id from majors m join faculties f on f.id = m.faculty_id
  where f.code = 'CoC' and m.code = 'DE'
) where major_id is null;
