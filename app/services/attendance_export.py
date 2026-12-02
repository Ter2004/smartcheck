"""Whole-term attendance workbook for one course (teacher export).

Columns are every date in the term whose weekday is in the course schedule;
rows are the enrolled students. Make-up sessions outside the schedule and
holidays are not modelled yet: a scheduled date with no session stays blank.
"""
import io
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

TZ = ZoneInfo("Asia/Bangkok")
PAGE = 1000  # PostgREST returns at most this many rows per request
ON_TIME, LATE, ABSENT, EXCUSED = "ตรงเวลา", "Late", "ไม่มา", "ลา"
STATUS_LABELS = {"present": ON_TIME, "manual": ON_TIME, "late": LATE, "absent": ABSENT, "excused": EXCUSED}
# One code per cell, shared by the Excel sheet and the teacher's class status page.
CODE_LABELS = {"present": ON_TIME, "late": LATE, "absent": ABSENT, "excused": EXCUSED, "": ""}
COLORS = {ON_TIME: ("C6EFCE", "006100"), LATE: ("FFEB9C", "9C5700"), ABSENT: ("FFC7CE", "9C0006"),
          EXCUSED: ("DDEBF7", "1F4E79")}
FONT = "Tahoma"  # covers Thai and Latin in one face


def read_all(make_query):
    """Every row of a query, page by page (one call silently stops at PAGE)."""
    rows = []
    while True:
        page = make_query().range(len(rows), len(rows) + PAGE - 1).execute().data or []
        rows.extend(page)
        if len(page) < PAGE:
            return rows


def term_dates(start_date, weeks, weekdays):
    """Every scheduled class date in the term (weekdays: 0=Mon, as in schedules)."""
    days = (start_date + timedelta(days=i) for i in range(weeks * 7))
    return [d for d in days if d.weekday() in weekdays]


def cell_code(day, today, session, row):
    """'present' | 'late' | 'absent' | '' (not yet, no class, or still open)."""
    if day > today or session is None:
        return ""  # not yet, or no class that day (holiday, server down)
    if row is not None:
        status = row.get("status")
        return "present" if status == "manual" else status if status in CODE_LABELS else ""
    return "" if session.get("is_open") else "absent"  # still open: not decided


def cell_status(day, today, session, row):
    return CODE_LABELS[cell_code(day, today, session, row)]


def local_date(timestamp):
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).astimezone(TZ).date()


def collect(db, course_id, term, today):
    """(dates, students) for the course: students = [{student_id, name, marks}]."""
    dates, _, students = collect_codes(db, course_id, term, today)
    for s in students:
        s["marks"] = [CODE_LABELS[c] for c in s.pop("codes")]
    return dates, students


def collect_codes(db, course_id, term, today):
    """(dates, sessions_by_date, students) with students = [{id, student_id, name, codes}]."""
    start = date.fromisoformat(str(term["start_date"]))
    weekdays = {s["day_of_week"] for s in read_all(lambda: db.table("schedules")
                .select("day_of_week").eq("course_id", course_id).order("id"))}
    dates = term_dates(start, int(term["weeks"]), weekdays)
    end = start + timedelta(weeks=int(term["weeks"]))
    sessions = read_all(lambda: db.table("sessions").select("id, start_time, is_open")
                        .eq("course_id", course_id)
                        .gte("start_time", f"{start.isoformat()}T00:00:00+07:00")
                        .lt("start_time", f"{end.isoformat()}T00:00:00+07:00").order("id"))
    by_date = {}
    for s in sessions:
        by_date.setdefault(local_date(s["start_time"]), s)
    session_ids = [s["id"] for s in by_date.values()]
    marks = {}
    if session_ids:
        for a in read_all(lambda: db.table("attendance").select("session_id, student_id, status")
                          .in_("session_id", session_ids).order("id")):
            marks[(a["session_id"], a["student_id"])] = a
    enrolled = read_all(lambda: db.table("course_enrollments")
                        .select("student_id, users(full_name, student_id, is_active)")
                        .eq("course_id", course_id).order("id"))
    students = []
    for e in enrolled:
        user = e.get("users") or {}
        row = [cell_code(d, today, by_date.get(d),
                         marks.get((by_date[d]["id"], e["student_id"])) if d in by_date else None)
               for d in dates]
        students.append({"id": e["student_id"], "student_id": user.get("student_id") or "",
                         "name": user.get("full_name") or "", "codes": row,
                         "active": user.get("is_active", True)})
    students.sort(key=lambda s: (s["student_id"], s["name"]))
    return dates, by_date, students


def _text(cell, value):
    # openpyxl stores any string starting with "=" as a formula; names are text.
    cell.value = value
    cell.data_type = "s"
    return cell


def build_workbook(course, term, dates, students):
    wb = Workbook()
    ws = wb.active
    ws.title = (course.get("code") or "attendance")[:31]
    _fill_sheet(ws, course, term, dates, students)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def _fill_sheet(ws, course, term, dates, students):
    """One course's whole-term grid on this sheet."""
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center")
    last_col = max(2 + len(dates), 3)
    last_letter = get_column_letter(last_col)

    section = f" sec {course['section']}" if course.get("section") else ""
    ws.merge_cells(f"A1:{last_letter}1")
    _text(ws["A1"], f"ตารางเช็คชื่อ — {course.get('code', '')}{section} {course.get('name', '')}".strip())
    ws["A1"].font = Font(name=FONT, size=14, bold=True)
    ws.merge_cells(f"A2:{last_letter}2")
    start = date.fromisoformat(str(term["start_date"]))
    end = start + timedelta(weeks=int(term["weeks"]) - 1, days=6)
    thai = lambda d: f"{d.day}/{d.month}/{d.year}"  # same style as the date headers
    _text(ws["A2"], f"ภาคเรียน {term['name']} · {term['weeks']} สัปดาห์ ({thai(start)} – {thai(end)})")
    ws["A2"].font = Font(name=FONT, size=10, color="595959")

    header_row, first = 4, 5
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for col, value in enumerate(["รหัสนักศึกษา", "ชื่อนักเรียน"] + dates, start=1):
        cell = ws.cell(row=header_row, column=col, value=value)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = center
        cell.border = box
        if isinstance(value, date):
            cell.number_format = "d/m/yyyy"

    for r, student in enumerate(students, start=first):
        _text(ws.cell(row=r, column=1), student["student_id"]).alignment = center
        _text(ws.cell(row=r, column=2), student["name"]).alignment = Alignment(vertical="center")
        for c, mark in enumerate(student["marks"], start=3):
            ws.cell(row=r, column=c, value=mark or None).alignment = center
        for c in range(1, 3 + len(dates)):
            ws.cell(row=r, column=c).border = box
            ws.cell(row=r, column=c).font = Font(name=FONT)

    last_row = first + max(len(students), 1) - 1
    if dates:
        status_range = f"C{first}:{get_column_letter(2 + len(dates))}{last_row}"
        dv = DataValidation(type="list", formula1='"' + ",".join(COLORS) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="สถานะไม่ถูกต้อง",
                            error="กรุณาเลือก ตรงเวลา, Late, ไม่มา หรือ ลา จากรายการ")
        dv.add(status_range)
        ws.add_data_validation(dv)
        for status, (fill, text) in COLORS.items():
            ws.conditional_formatting.add(status_range, CellIsRule(
                operator="equal", formula=[f'"{status}"'],
                fill=PatternFill("solid", fgColor=fill, bgColor=fill), font=Font(color=text, bold=True)))

    legend = last_row + 2
    ws.cell(row=legend, column=1, value="สถานะ").font = Font(name=FONT, bold=True)
    notes = {ON_TIME: "มาเรียน (รวมที่อาจารย์เช็คชื่อให้)", LATE: "มาสาย (เช็คชื่อหลังเริ่มคาบเกิน 15 นาที)",
             ABSENT: "ขาดเรียน / ไม่ได้เช็คชื่อในคาบที่ปิดแล้ว", EXCUSED: "ลา (นับเป็นมาเรียน)"}
    for i, (status, (fill, text)) in enumerate(COLORS.items()):
        cell = ws.cell(row=legend + i, column=2, value=status)
        cell.fill = PatternFill("solid", fgColor=fill)
        cell.font = Font(name=FONT, color=text, bold=True)
        cell.alignment = center
        cell.border = box
        ws.cell(row=legend + i, column=3, value=notes[status]).font = Font(name=FONT, color="595959")
    ws.cell(row=legend + len(COLORS), column=2,
            value="ช่องว่าง = ยังไม่ถึงวันเรียน หรือไม่มีคาบในวันนั้น · แก้ในไฟล์นี้ไม่เปลี่ยนข้อมูลในระบบ"
            ).font = Font(name=FONT, italic=True, color="7F7F7F")

    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 26
    for c in range(3, 3 + len(dates)):
        ws.column_dimensions[get_column_letter(c)].width = 14  # fits "13/10/2026" in bold
    ws.row_dimensions[header_row].height = 22
    ws.freeze_panes = f"C{first}"
    ws.sheet_view.showGridLines = False
    ws.page_setup.orientation = "landscape"


MIN_PCT = 70   # same exam rule as attendance_summary.MIN_ATTENDANCE_PCT


def course_stats(dates, students):
    """Classes held, average attendance % and students below the rule, from the marks."""
    held_cols = sum(1 for i in range(len(dates)) if any(s["marks"][i] for s in students))
    pcts = []
    for s in students:
        held = sum(1 for m in s["marks"] if m)
        if held:
            pcts.append(100 * sum(1 for m in s["marks"] if m in (ON_TIME, LATE, EXCUSED)) / held)
    return {"held": held_cols, "avg": round(sum(pcts) / len(pcts)) if pcts else None,
            "below": sum(1 for p in pcts if p < MIN_PCT)}


def _sheet_title(course, used):
    """A unique sheet name (31 characters at most, no [ ] : * ? / or backslash), e.g. 977-101 s1."""
    base = (course.get("code") or "course") + (f" s{course['section']}" if course.get("section") else "")
    base = "".join("-" if ch in "[]:*?/\\" else ch for ch in base)[:28]
    title, n = base, 2
    while title in used:
        title, n = f"{base}~{n}", n + 1
    used.add(title)
    return title


def build_term_workbook(term, items):
    """Every course of one term in one file (admin, 2026-12-02): a summary sheet,
    then one sheet per course. items = [(course, teacher name, dates, students)]."""
    wb = Workbook()
    ws = wb.active
    ws.title = "สรุป"
    _text(ws["A1"], f"สรุปการเข้าเรียน ภาคเรียน {term['name']}").font = Font(name=FONT, size=14, bold=True)
    start = date.fromisoformat(str(term["start_date"]))
    end = start + timedelta(weeks=int(term["weeks"])) - timedelta(days=1)
    _text(ws["A2"], f"{start.day}/{start.month}/{start.year} – {end.day}/{end.month}/{end.year} · "
                    f"{len(items)} วิชา · เกณฑ์มีสิทธิ์สอบ {MIN_PCT}%").font = Font(name=FONT, size=10, color="595959")
    head = ["รหัสวิชา", "sec", "ชื่อวิชา", "อาจารย์", "นักศึกษา", "คาบที่สอน", "เข้าเรียนเฉลี่ย %",
            f"ต่ำกว่า {MIN_PCT}%"]
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for col, value in enumerate(head, start=1):
        cell = ws.cell(row=4, column=col, value=value)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    used = {"สรุป"}
    for r, (course, teacher, dates, students) in enumerate(items, start=5):
        stats = course_stats(dates, students)
        row = [course.get("code") or "", course.get("section") or "", course.get("name") or "",
               teacher or "", len(students), stats["held"], stats["avg"], stats["below"]]
        for col, value in enumerate(row, start=1):
            cell = ws.cell(row=r, column=col)
            if isinstance(value, str):
                _text(cell, value)
            else:
                cell.value = value
            cell.font = Font(name=FONT, color="9C0006" if col == 8 and value else None)
        sheet = wb.create_sheet(_sheet_title(course, used))
        _fill_sheet(sheet, course, term, dates, students)
    for col, width in zip("ABCDEFGH", (14, 6, 36, 24, 10, 10, 16, 12)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A5"
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
