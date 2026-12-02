"""Give the test teachers firstname.lastname codes (2026-12-02, Phase 20c).

The owner asked for the shortcut accounts to be named by number so it is clear
whose classes are whose: t1 = One Jaidee (one.jaidee), t2 = Two Srisuk, ...
Any other teacher keeps their name and gets a code from it (Jinshi Sawasdee ->
jinshi.sawasdee). Only the users row changes; the sign-in email and password
stay the same, because login looks the email up from the code.

    python scripts/teacher_usernames.py          # show what would change
    python scripts/teacher_usernames.py --apply
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RENAME = {   # old code -> new English name (the shortcut accounts t1..t6)
    "01SJ": "One Jaidee",
    "01WS": "Two Srisuk",
    "01PM": "Three Mankong",
    "01NK": "Four Kaewsai",
    "01TR": "Five Rungruang",
    "01KT": "Six Thongdee",
}


def main(apply):
    from app import create_app
    import app as A
    from app.services import academic
    create_app()
    db = A.supabase_admin
    teachers = (db.table("users").select("id, email, full_name, teacher_code")
                .eq("role", "teacher").order("email").execute().data or [])
    taken = {t["teacher_code"] for t in teachers if academic.TEACHER_CODE.match(t["teacher_code"] or "")}
    for t in teachers:
        old = t["teacher_code"] or ""
        if academic.TEACHER_CODE.match(old):
            continue                                   # already firstname.lastname
        name = RENAME.get(old, t["full_name"])
        code, error = academic.new_teacher_code(name, taken)
        if error:
            print(f"SKIP {old} {t['full_name']}: {error}")
            continue
        print(f"{t['email']:28} {old:6} {t['full_name']:22} -> {name:18} {code}")
        if apply:
            db.table("users").update({"teacher_code": code, "full_name": name, "name_en": name}) \
                .eq("id", t["id"]).execute()
    print("applied" if apply else "dry run (add --apply)")


if __name__ == "__main__":
    main("--apply" in sys.argv)
