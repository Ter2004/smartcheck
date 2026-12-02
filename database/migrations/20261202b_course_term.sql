-- 2026-12-02: a course belongs to one term (e.g. 977-909 of 2/2569). Only the
-- current term's courses get classes, and only between its start and start + weeks.
-- A new term can copy last year's courses and schedules (no students).

-- Term names are unique: "1/2569" means one term.
alter table public.terms add constraint terms_name_key unique (name);

alter table public.courses add column if not exists term_id uuid
    references public.terms(id) on delete restrict;
create index if not exists courses_term_id_idx on public.courses (term_id);

-- Courses of the current term's semester join the current term (1/2569 -> semester 1).
-- Other semesters stay without a term until that term is set on the term page.
update public.courses c
set term_id = t.id
from (select id, name from public.terms order by start_date desc limit 1) t
where c.term_id is null
  and trim(c.semester::text) = trim(split_part(t.name, '/', 1));

notify pgrst, 'reload schema';
