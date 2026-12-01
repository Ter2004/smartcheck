"""Faculty / major / year level of students (Phase 4, 2026-11-30).

A student's faculty comes from their major (users.major_id -> majors.faculty_id).
The admin pages share one filter: ?faculty=<id>&major=<id>&year=<1-8>.
Lists are small (one campus), so rows are filtered in Python after one read.
"""
from app import supabase_admin

YEARS = range(1, 9)


def catalog():
    """(faculties, majors_by_id). Each faculty dict gets a 'majors' list, sorted by code.

    Rows are read with '*' so the page still works before the 'number' column
    exists (migration 20261201f); 'number' is then None.
    """
    faculties = (supabase_admin.table("faculties").select("*")
                 .order("code").execute().data or [])
    majors = (supabase_admin.table("majors").select("*")
              .order("code").execute().data or [])
    by_faculty = {f["id"]: f for f in faculties}
    for f in faculties:
        f["majors"] = []
    majors_by_id = {}
    for m in majors:
        m["faculty"] = by_faculty.get(m["faculty_id"])
        majors_by_id[m["id"]] = m
        if m["faculty"]:
            m["faculty"]["majors"].append(m)
    return faculties, majors_by_id


def parse_filter(args):
    """The filter from a request's query string; unknown values are dropped."""
    year = args.get("year", "")
    return {
        "faculty": args.get("faculty", "").strip(),
        "major": args.get("major", "").strip(),
        "year": int(year) if year.isdigit() and int(year) in YEARS else None,
    }


def is_active(flt):
    return bool(flt["faculty"] or flt["major"] or flt["year"])


def matches(user, flt, majors_by_id):
    """True if a user row (with major_id, year_level) passes the filter."""
    if not user:
        return False
    major = majors_by_id.get(user.get("major_id"))
    if flt["major"] and (not major or major["id"] != flt["major"]):
        return False
    if flt["faculty"] and (not major or major["faculty_id"] != flt["faculty"]):
        return False
    if flt["year"] and user.get("year_level") != flt["year"]:
        return False
    return True


def label(user, majors_by_id):
    """'CoC · SE · ปี 3' for display, or '' when nothing is set."""
    if not user:
        return ""
    major = majors_by_id.get(user.get("major_id"))
    parts = []
    if major:
        if major.get("faculty"):
            parts.append(major["faculty"]["code"])
        parts.append(major["code"])
    if user.get("year_level"):
        parts.append(f"ปี {user['year_level']}")
    return " · ".join(parts)


def profile(user):
    """{'faculty', 'major', 'year'} full names for a student's own profile; None when unset."""
    if not user or not (user.get("major_id") or user.get("year_level")):
        return None
    info = {"faculty": None, "major": None, "year": user.get("year_level")}
    if user.get("major_id"):
        res = (supabase_admin.table("majors").select("code, name, faculties(code, name)")
               .eq("id", user["major_id"]).maybe_single().execute())
        major = res.data if res else None
        if major:
            info["major"] = f"{major['name']} ({major['code']})"
            fac = major.get("faculties")
            if fac:
                info["faculty"] = f"{fac['name']} ({fac['code']})"
    return info


def find_major(faculties, faculty_code, major_code):
    """majors.id for (faculty code, major code), matched without case; None if unknown."""
    fc, mc = (faculty_code or "").strip().lower(), (major_code or "").strip().lower()
    for f in faculties:
        if f["code"].lower() == fc:
            for m in f["majors"]:
                if m["code"].lower() == mc:
                    return m["id"]
    return None


def csv_fields(row, faculties):
    """(fields, error) from a CSV row's optional faculty, major and year_level columns.

    Blank columns are left out of fields (they do not clear existing data). A major
    needs its faculty, because major codes repeat across faculties.
    """
    fields = {}
    fac = (row.get("faculty") or "").strip()
    maj = (row.get("major") or "").strip()
    year = (row.get("year_level") or "").strip()
    if maj or fac:
        if not (maj and fac):
            return None, "ต้องใส่ทั้ง faculty และ major"
        major_id = find_major(faculties, fac, maj)
        if not major_id:
            return None, f"ไม่พบสาขา {maj} ในคณะ {fac}"
        fields["major_id"] = major_id
    if year:
        if not (year.isdigit() and int(year) in YEARS):
            return None, "year_level ต้องเป็น 1–8"
        fields["year_level"] = int(year)
    return fields, None


def parse_code_name(form):
    """(code, name, error) for the faculty / major forms."""
    code = (form.get("code") or "").strip()
    name = (form.get("name") or "").strip()
    if not code or not name:
        return None, None, "กรุณาใส่ทั้งรหัสและชื่อ"
    if len(code) > 20 or " " in code:
        return None, None, "รหัสต้องไม่มีช่องว่าง และยาวไม่เกิน 20 ตัว"
    return code, name, None


def parse_number(form):
    """(number, error) for the optional two-digit number field; (None, None) when blank."""
    raw = (form.get("number") or "").strip()
    if not raw:
        return None, None
    if not raw.isdigit() or not 1 <= int(raw) <= 99:
        return None, "เลขต้องเป็น 1–99"
    return int(raw), None


def next_number(rows):
    """The first free number 1–99 among rows' 'number' values (for a new faculty or major)."""
    used = {r.get("number") for r in rows}
    return next((n for n in range(1, 100) if n not in used), None)


def parse_update(form, majors_by_id):
    """(fields, error) for an admin edit: major_id and year_level, either may be blank."""
    major_id = form.get("major_id", "").strip() or None
    year = form.get("year_level", "").strip()
    if major_id and major_id not in majors_by_id:
        return None, "ไม่พบสาขานี้"
    if year and not (year.isdigit() and int(year) in YEARS):
        return None, "ชั้นปีต้องเป็น 1–8"
    return {"major_id": major_id, "year_level": int(year) if year else None}, None
