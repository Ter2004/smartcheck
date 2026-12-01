"""One-off (2026-12-02): test accounts get English names (names are English only now).

Students are matched by student ID, teachers take their stored name_en.

    python scripts/english_names.py            # show the plan only
    python scripts/english_names.py --apply    # write it
"""
import sys

sys.path.insert(0, ".")

import app as smartcheck  # noqa: E402

smartcheck.create_app()
from app import supabase_admin as db  # noqa: E402
from app.services import academic  # noqa: E402

STUDENTS = {
    "660105001": "Thanakorn Srisuk",
    "660105002": "Pimchanok Kaewmanee",
    "660105003": "Kamonchanok Thongdee",
    "660105004": "Phumiphat Chanphen",
    "660105005": "Siriporn Wongyai",
    "660105006": "Teerapat Saithong",
    "660105007": "Paweena Meesuk",
    "670105001": "Anucha Promwong",
    "690101001": "Nattawut Boonma",
}


def main(apply):
    users = (db.table("users").select("id, role, full_name, student_id, name_en")
             .in_("role", ["student", "teacher"]).execute().data or [])
    plan = []
    for u in users:
        if academic.ENGLISH_NAME.fullmatch(u["full_name"] or ""):
            continue                                    # already English
        new = STUDENTS.get(u.get("student_id") or "") if u["role"] == "student" else u.get("name_en")
        if not new:
            print(f"  skip {u['full_name']}: no English name known")
            continue
        print(f"  {u.get('student_id') or u['role']:>9}  {u['full_name']}  ->  {new}")
        plan.append((u["id"], new))
    if not apply:
        print(f"{len(plan)} to change. Run with --apply to write.")
        return
    for uid, name in plan:
        db.table("users").update({"full_name": name}).eq("id", uid).execute()
    print(f"changed {len(plan)}")


if __name__ == "__main__":
    main("--apply" in sys.argv)
