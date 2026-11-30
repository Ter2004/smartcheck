-- One-off sessions created by an admin have no weekly schedule, so the scheduler
-- needs their planned end to close them. end_time keeps meaning "actually ended".
alter table sessions add column if not exists planned_end timestamptz;
comment on column sessions.planned_end is 'Planned end of a one-off session created by an admin (no weekly schedule). end_time stays the actual end.';
