"""One-off (2026-12-02): give the test teachers t1-t6 made-up names and teacher codes.

All six go to CoC / DE; codes are the faculty number (CoC 01) + initials of the English name.
Login keeps the same password; only the teacher code is new.

    python scripts/name_test_teachers.py            # show the plan only
    python scripts/name_test_teachers.py --apply    # write it
"""
import sys

sys.path.insert(0, ".")

import app as smartcheck  # noqa: E402

smartcheck.create_app()
from app import supabase_admin as db  # noqa: E402
from app.services import academic  # noqa: E402

# Made-up names (not real people).
NAMES = {
    "t1": ("อ.สมชาย ใจดี", "Somchai Jaidee"),
    "t2": ("อ.วิภา ศรีสุข", "Wipa Srisuk"),
    "t3": ("อ.ประเสริฐ มั่นคง", "Prasert Mankong"),
    "t4": ("อ.นภา แก้วใส", "Napa Kaewsai"),
    "t5": ("อ.ธนพล รุ่งเรือง", "Thanaphon Rungruang"),
    "t6": ("อ.กมลวรรณ ทองดี", "Kamonwan Thongdee"),
}
FACULTY, MAJOR = "CoC", "DE"


def main(apply):
    faculties, majors_by_id = academic.catalog()
    major = majors_by_id.get(academic.find_major(faculties, FACULTY, MAJOR))
    teachers = (db.table("users").select("id, email, full_name, teacher_code")
                .eq("role", "teacher").execute().data or [])
    taken = {t["teacher_code"] for t in teachers if t.get("teacher_code")}
    plan = []
    for t in teachers:
        alias = (t.get("email") or "").split("@")[0]
        if alias not in NAMES or t.get("teacher_code"):
            continue
        name_th, name_en = NAMES[alias]
        code, error = academic.new_teacher_code(name_en, major["faculty"], taken)
        if error:
            print(f"  skip {alias}: {error}")
            continue
        print(f"  {alias:>3} -> {code:<6} {name_th} ({name_en})")
        plan.append((t["id"], {"full_name": name_th, "name_en": name_en,
                               "teacher_code": code, "major_id": major["id"]}))
    if not apply:
        print(f"{len(plan)} to change. Run with --apply to write.")
        return
    for uid, fields in plan:
        db.table("users").update(fields).eq("id", uid).eq("role", "teacher").execute()
    print(f"changed {len(plan)}")


if __name__ == "__main__":
    main("--apply" in sys.argv)
