-- Phase 3 (2026-11-30): faculty, major and year level for students.
-- A student's faculty comes from their major; major codes are unique only inside a
-- faculty (COE exists in both FTE and CoC). Seed list: database/seed/faculties_majors.md

create table faculties (
  id         uuid primary key default gen_random_uuid(),
  code       text not null unique,
  name       text not null,
  created_at timestamptz not null default now()
);

create table majors (
  id         uuid primary key default gen_random_uuid(),
  faculty_id uuid not null references faculties(id) on delete restrict,
  code       text not null,
  name       text not null,
  created_at timestamptz not null default now(),
  unique (faculty_id, code)
);

alter table users
  add column year_level smallint check (year_level between 1 and 8),
  add column major_id   uuid references majors(id) on delete set null;

alter table faculties enable row level security;
alter table majors    enable row level security;

insert into faculties (code, name) values
  ('FHT','คณะการบริการและการท่องเที่ยว'), ('FTE','คณะเทคโนโลยีและสิ่งแวดล้อม'),
  ('FIS','คณะวิเทศศึกษา'),               ('CoC','วิทยาลัยการคอมพิวเตอร์');

insert into majors (faculty_id, code, name)
select f.id, m.code, m.name from (values
  ('FHT','HTM','การจัดการโรงแรม'), ('FHT','HPM','การจัดการการบริการ'), ('FHT','TRM','การจัดการการท่องเที่ยว'),
  ('FTE','COE','วิศวกรรมคอมพิวเตอร์'), ('FTE','GEO','ภูมิสารสนเทศสิ่งแวดล้อม'), ('FTE','ETM','เทคโนโลยีและการจัดการสิ่งแวดล้อม'),
  ('FIS','IBC','วิเทศธุรกิจ (จีน)'), ('FIS','CNS','จีนศึกษา'), ('FIS','THS','ไทยศึกษา'),
  ('FIS','IBK','วิเทศธุรกิจ (เกาหลี)'), ('FIS','KRS','เกาหลีศึกษา'),
  ('CoC','COE','วิศวกรรมคอมพิวเตอร์'), ('CoC','EB','ธุรกิจอิเล็กทรอนิกส์'),
  ('CoC','IT','เทคโนโลยีสารสนเทศ'), ('CoC','SE','วิศวกรรมซอฟต์แวร์')
) as m(fcode, code, name) join faculties f on f.code = m.fcode;
