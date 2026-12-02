"""Faculty / major / year level of students (Phase 4, 2026-11-30).

A student's faculty comes from their major (users.major_id -> majors.faculty_id).
The admin pages share one filter: ?faculty=<id>&major=<id>&year=<1-8>.
Lists are small (one campus), so rows are filtered in Python after one read.
"""
import re
import threading
import time
from datetime import date, datetime, timedelta, timezone

from app import supabase_admin

YEARS = range(1, 9)

# New student IDs (2026-12-01): YY FF MM NNN, nine digits, e.g. 660105001 =
# entered 2566, faculty 01, major 05, student 001. The year level comes from YY.
NEW_ID = re.compile(r"^\d{9}$")
_YEAR_TTL = 300                      # seconds the academic year is reused before reading again
_year_cache = {"at": 0.0, "value": None}
_year_lock = threading.Lock()


def _year_from_date(today):
    """Thai academic year (B.E.) when no term is set: a year runs June to May."""
    return today.year + 543 - (1 if today.month < 6 else 0)


def academic_year(today=None):
    """The current academic year in B.E., e.g. 2569.

    Taken from the current term's name ("1/2569"; the latest start_date is the current
    term, as on the term page), else from the date. Cached for a few minutes.
    """
    now = time.monotonic()
    with _year_lock:
        if _year_cache["value"] and now - _year_cache["at"] < _YEAR_TTL and today is None:
            return _year_cache["value"]
    value = None
    try:
        # A term set ahead (1/2570 in May) moves nobody up until it starts.
        term = pick_current(_read_terms(supabase_admin), today)
        found = re.search(r"(25\d\d)", term["name"]) if term else None
        value = int(found.group(1)) if found else None
    except Exception:
        value = None                 # terms table unreadable: fall back to the date
    value = value or _year_from_date(today or date.today())
    if today is None:
        with _year_lock:
            _year_cache.update(at=now, value=value)
    return value


_SEMESTER_TTL = 60                   # seconds; a new term starts its courses within a minute
_term_cache = {"at": 0.0, "value": None, "read": False}


def term_semester(name):
    """The semester number in a term name ("2/2569" -> "2"); None when the name has none."""
    found = re.match(r"\s*([123])\s*/", name or "")
    return found.group(1) if found else None


_BANGKOK = timezone(timedelta(hours=7))


def _read_terms(db):
    """The latest terms, newest start first."""
    return (db.table("terms").select("id, name, start_date, weeks")
            .order("start_date", desc=True).limit(12).execute().data or [])


def started_terms(db, today=None):
    """Terms that have started, newest first: the current one and the past ones
    a page can look back at (2026-12-02). A term set ahead is left out."""
    today = today or datetime.now(_BANGKOK).date()
    return [t for t in _read_terms(db)
            if t.get("name") and t.get("start_date")
            and date.fromisoformat(str(t["start_date"])[:10]) <= today]


def term_finished(term, today=None):
    """True once the term's last class day has passed."""
    today = today or datetime.now(_BANGKOK).date()
    return bool(term) and today >= term_span(term)[1]


# A teacher may fix a finished term's attendance for this many days after its
# last class day; then it is locked (owner decision 2026-12-02).
EDIT_GRACE_DAYS = 14


def edit_deadline(day, terms):
    """Last day a class on this date may be edited: its term's last class day plus
    EDIT_GRACE_DAYS. None when the date is in no term (nothing is locked)."""
    for t in terms or []:
        if not t.get("start_date"):
            continue
        first, after = term_span(t)
        if first <= day < after:
            return after - timedelta(days=1) + timedelta(days=EDIT_GRACE_DAYS)
    return None


def pick_current(rows, today=None):
    """The current term among rows (newest first): the latest one that has started.

    A term set ahead of time (2/2569 starting in January) is not current until its
    first day, so the running term keeps its classes (2026-12-02). None when no
    term has started. A row without a start date counts as started.
    """
    today = today or datetime.now(_BANGKOK).date()
    for row in rows:
        if not row.get("name"):
            continue
        start = row.get("start_date")
        if not start or date.fromisoformat(str(start)[:10]) <= today:
            return row
    return None


def current_term(db=None):
    """The current term row (id, name, start_date, weeks) or None.

    With db (a page's client) it is read now; without, it is cached for a minute
    (the scheduler). A read error gives None, which filters nothing, so a database
    hiccup never stops every class.
    """
    if db is not None:
        return pick_current(_read_terms(db))
    now = time.monotonic()
    with _year_lock:
        if _term_cache["read"] and now - _term_cache["at"] < _SEMESTER_TTL:
            return _term_cache["value"]
    try:
        value = pick_current(_read_terms(supabase_admin))
    except Exception:
        return None
    if value and not value.get("start_date"):
        value = None
    with _year_lock:
        _term_cache.update(at=now, value=value, read=True)
    return value


def current_semester():
    """The current term's semester ("1", "2" or "3"), or None when no term is set."""
    term = current_term()
    return term_semester(term["name"]) if term else None


def in_semester(course, semester):
    """True if the course runs in this semester (no semester known: every course does)."""
    return not semester or str((course or {}).get("semester") or "").strip() in ("", semester)


def term_span(term):
    """(first day, day after the last) of a term: start_date + weeks."""
    start = date.fromisoformat(str(term["start_date"])[:10])
    return start, start + timedelta(weeks=int(term.get("weeks") or 16))


def in_term(course, term, strict=False):
    """True if the course belongs to this term (2026-12-02).

    A course with a term_id runs only in that term. One without (made before
    terms were linked) runs when its semester matches the term's.
    """
    if not term:
        return True
    term_id = (course or {}).get("term_id")
    if term_id or strict:
        # strict: a look back at a past term shows only the courses linked to it.
        return term_id == term.get("id")
    return in_semester(course, term_semester(term.get("name")))


def year_of(user, year_be=None):
    """A student's year level: from a new nine-digit ID, else the stored year_level.

    year_be is the academic year (B.E.); read once with academic_year() when not given.
    """
    if not user:
        return None
    sid = (user.get("student_id") or "").strip()
    if NEW_ID.match(sid):
        level = (year_be or academic_year()) % 100 - int(sid[:2]) + 1
        return level if level >= 1 else None
    return user.get("year_level")


def apply_years(rows, key=None):
    """Set 'year_level' (and 'year_from_id') on each row, or on row[key], from year_of()."""
    year_be = academic_year()
    for row in rows:
        user = row.get(key) if key else row
        if user:
            user["year_from_id"] = bool(NEW_ID.match((user.get("student_id") or "").strip()))
            user["year_level"] = year_of(user, year_be)
    return rows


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
    faculty_id = major["faculty_id"] if major else user.get("faculty_id")
    if flt["faculty"] and faculty_id != flt["faculty"]:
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
    year = year_of(user)
    if not user or not (user.get("major_id") or year):
        return None
    info = {"faculty": None, "major": None, "year": year}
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


def find_faculty(faculties, faculty_code):
    """The faculty dict for a code, matched without case; None if unknown."""
    fc = (faculty_code or "").strip().lower()
    return next((f for f in faculties if f["code"].lower() == fc), None)


def teacher_faculty(user, faculties):
    """A teacher's stored faculty (users.faculty_id, 2026-12-02); None if not set."""
    fid = (user or {}).get("faculty_id")
    return next((f for f in faculties if f["id"] == fid), None) if fid else None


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


def entry_year(row, year_be):
    """(entry year B.E., error) for a new student's CSV row.

    entry_year "2566" or "66" wins; else it is worked out from year_level
    (year 4 in 2569 -> 2566); both blank -> a first-year student of this year.
    """
    raw = (row.get("entry_year") or "").strip()
    if raw:
        if not raw.isdigit() or len(raw) not in (2, 4):
            return None, "entry_year ต้องเป็นปี พ.ศ. เช่น 2569 หรือ 69"
        value = int(raw) if len(raw) == 4 else 2500 + int(raw)
        if not year_be - 10 <= value <= year_be + 1:
            return None, f"entry_year {raw} ไม่อยู่ในช่วงที่รับได้"
        return value, None
    level = (row.get("year_level") or "").strip()
    if level.isdigit() and int(level) in YEARS:
        return year_be - int(level) + 1, None
    return year_be, None


def new_student_id(entry_be, major, taken):
    """The next free nine-digit ID YY FF MM NNN for this entry year and major.

    taken is the set of student IDs already used; the new ID is added to it, so
    several rows of one import get 001, 002... Returns (id, error).
    """
    faculty = (major or {}).get("faculty") or {}
    if not major or not major.get("number") or not faculty.get("number"):
        return None, "ยังไม่มีเลขคณะหรือเลขสาขา (ตั้งที่หน้าคณะและสาขา)"
    prefix = f"{entry_be % 100:02d}{faculty['number']:02d}{major['number']:02d}"
    used = [int(t[6:]) for t in taken if t and NEW_ID.match(t) and t.startswith(prefix)]
    seq = max(used, default=0) + 1
    if seq > 999:
        return None, f"รหัสกลุ่ม {prefix} เต็มแล้ว (999 คน)"
    sid = f"{prefix}{seq:03d}"
    taken.add(sid)
    return sid, None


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


# Teacher codes (2026-12-02): firstname.lastname from the English name, lower case,
# e.g. Thanin Thongdee -> thanin.thongdee. The same full name gets a number
# (thanin.thongdee2). The faculty is stored on the user (users.faculty_id); a major
# is optional. Replaced faculty number + initials (01SJ), which clashed too often.
TEACHER_CODE = re.compile(r"^[a-z]+\.[a-z]+\d{0,2}$")


# Names are typed in English only (2026-12-02): no switching the keyboard to Thai.
ENGLISH_NAME = re.compile(r"[A-Za-z][A-Za-z .'-]*")
# Titles before a name that are not part of the teacher-code initials.
_TITLES = {"dr", "mr", "mrs", "ms", "miss", "prof", "asst", "assoc", "aj", "ajarn", "ajahn"}


def clean_name(value):
    """(name, error): an English name with spaces tidied, at most 100 characters."""
    name = " ".join((value or "").split())
    if not name:
        return None, "กรุณาใส่ชื่อ-นามสกุล"
    if len(name) > 100:
        return None, "ชื่อยาวเกิน 100 ตัว"
    if not ENGLISH_NAME.fullmatch(name):
        return None, "ชื่อต้องเป็นภาษาอังกฤษ เช่น Somchai Jaidee"
    return name, None


def teacher_username(name_en):
    """(base code, error) from an English name: first and last word, letters only.

    Titles (Dr., Asst. Prof., Aj.) are skipped; a middle name is left out:
    "Dr. Mary Ann O'Neil" -> mary.oneil.
    """
    words = [w for w in (name_en or "").split() if w.lower().strip(".") not in _TITLES]
    words = [re.sub(r"[^a-z]", "", w.lower()) for w in words]
    words = [w for w in words if w]
    if len(words) < 2:
        return None, "กรุณาใส่ชื่อและนามสกุลภาษาอังกฤษ เช่น Somchai Jaidee"
    base = f"{words[0]}.{words[-1]}"
    if len(base) > 58:
        return None, "ชื่อและนามสกุลยาวเกินไปสำหรับรหัส"
    return base, None


def new_teacher_code(name_en, taken):
    """(code, error): firstname.lastname, or with a number when that is taken.

    taken is the set of codes already used (any case); the new code is added to it.
    """
    base, error = teacher_username(name_en)
    if error:
        return None, error
    used = {str(t).lower() for t in taken if t}
    for n in range(1, 100):
        code = base if n == 1 else f"{base}{n}"
        if code not in used:
            taken.add(code)
            return code, None
    return None, f"รหัส {base} ถูกใช้ครบแล้ว"
