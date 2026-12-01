"""One-off (2026-12-01): give students with an old-format ID a nine-digit ID YY FF MM NNN.

The entry year comes from the stored year level and the current academic year
(year 4 in 2569 -> 2566). Login is by email and history is linked to the account,
not the ID, so nothing else changes. Students without a major or year are listed
and skipped.

    python scripts/renumber_student_ids.py            # show the plan only
    python scripts/renumber_student_ids.py --apply    # write it
"""
import sys

sys.path.insert(0, ".")

import app as smartcheck  # noqa: E402

smartcheck.create_app()
from app import supabase_admin as db  # noqa: E402
from app.services import academic  # noqa: E402


def main(apply):
    _, majors_by_id = academic.catalog()
    year_be = academic.academic_year()
    users = (db.table("users").select("id, student_id, full_name, major_id, year_level")
             .eq("role", "student").order("student_id").execute().data or [])
    taken = {u["student_id"] for u in users if u.get("student_id")}
    plan = []
    print(f"academic year {year_be}")
    for u in users:
        old = (u.get("student_id") or "").strip()
        if academic.NEW_ID.match(old):
            continue
        if not u.get("major_id") or not u.get("year_level"):
            print(f"  skip {old or '-':>9}  {u['full_name']}: no major or year")
            continue
        entry_be, _ = academic.entry_year({"year_level": str(u["year_level"])}, year_be)
        new, error = academic.new_student_id(entry_be, majors_by_id.get(u["major_id"]), taken)
        if error:
            print(f"  skip {old:>9}  {u['full_name']}: {error}")
            continue
        major = majors_by_id[u["major_id"]]
        print(f"  {old:>9} -> {new}  year {u['year_level']}  {major['faculty']['code']} {major['code']}  {u['full_name']}")
        plan.append((u["id"], new))
    if not apply:
        print(f"{len(plan)} to change. Run with --apply to write.")
        return
    for uid, new in plan:
        db.table("users").update({"student_id": new}).eq("id", uid).eq("role", "student").execute()
    print(f"changed {len(plan)}")


if __name__ == "__main__":
    main("--apply" in sys.argv)
