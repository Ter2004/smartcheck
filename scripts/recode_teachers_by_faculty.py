"""One-off (2026-12-02): teacher codes move from major number to faculty number.

05SJ (major DE = 05) becomes 01SJ (faculty CoC = 01). The initials and any clash
number are kept unless the new code is taken.

    python scripts/recode_teachers_by_faculty.py            # show the plan only
    python scripts/recode_teachers_by_faculty.py --apply    # write it
"""
import sys

sys.path.insert(0, ".")

import app as smartcheck  # noqa: E402

smartcheck.create_app()
from app import supabase_admin as db  # noqa: E402
from app.services import academic  # noqa: E402


def main(apply):
    _, majors_by_id = academic.catalog()
    teachers = (db.table("users").select("id, full_name, teacher_code, name_en, major_id")
                .eq("role", "teacher").not_.is_("teacher_code", "null").execute().data or [])
    taken = set()
    plan = []
    for t in sorted(teachers, key=lambda t: t["teacher_code"]):
        major = majors_by_id.get(t.get("major_id"))
        faculty = (major or {}).get("faculty")
        if not faculty:
            print(f"  skip {t['teacher_code']}  {t['full_name']}: no major, faculty unknown")
            taken.add(t["teacher_code"])
            continue
        code, error = academic.new_teacher_code(t.get("name_en"), faculty, taken)
        if error:
            print(f"  skip {t['teacher_code']}  {t['full_name']}: {error}")
            continue
        print(f"  {t['teacher_code']:>6} -> {code:<6} {t['full_name']}")
        if code != t["teacher_code"]:
            plan.append((t["id"], code))
    if not apply:
        print(f"{len(plan)} to change. Run with --apply to write.")
        return
    for uid, code in plan:
        db.table("users").update({"teacher_code": code}).eq("id", uid).eq("role", "teacher").execute()
    print(f"changed {len(plan)}")


if __name__ == "__main__":
    main("--apply" in sys.argv)
