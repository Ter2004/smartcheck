-- 2026-11-30: replace the first major list with the owner's current one.
-- No student had a major yet, so the old rows are removed outright.
-- Language and Culture (LC) is split by language so lists can be filtered per language.
delete from majors;

insert into majors (faculty_id, code, name)
select f.id, m.code, m.name from (values
  ('FHT','HER','การจัดการโรงแรมนานาชาติ อิเวนต์ และภัตตาคาร'),
  ('FHT','TAM','การจัดการธุรกิจการท่องเที่ยวและการบิน'),
  ('FHT','EBI','การเป็นผู้ประกอบการและนวัตกรรมทางธุรกิจ'),
  ('FTE','EST','วิทยาศาสตร์และเทคโนโลยีสิ่งแวดล้อม'),
  ('FTE','MCM','วิทยาศาสตร์ทางทะเลและการจัดการชายฝั่ง'),
  ('FTE','GEO','ภูมิสารสนเทศ'),
  ('FIS','IB','ธุรกิจระหว่างประเทศ'),
  ('FIS','LC-CN','ภาษาและวัฒนธรรมจีน'),
  ('FIS','LC-KR','ภาษาและวัฒนธรรมเกาหลี'),
  ('FIS','LC-TH','ภาษาและวัฒนธรรมไทย'),
  ('FIS','LC-EU','ภาษาและวัฒนธรรมยุโรป'),
  ('FIS','EIB','ภาษาอังกฤษเพื่อธุรกิจระหว่างประเทศ'),
  ('CoC','DE','วิศวกรรมดิจิทัล'),
  ('CoC','DBIZ','ธุรกิจดิจิทัล'),
  ('CoC','COMP','การคอมพิวเตอร์'),
  ('CoC','AISE','วิศวกรรมปัญญาประดิษฐ์และระบบอัจฉริยะ'),
  ('CoC','AISE-DD','วิศวกรรมปัญญาประดิษฐ์และระบบอัจฉริยะ (Dual Degree)')
) as m(fcode, code, name) join faculties f on f.code = m.fcode;
