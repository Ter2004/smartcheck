"""Render the poster's phone screens from the app's own templates with sample data.

Writes static HTML (scripts stripped, one state forced visible) to poster/.build/screens/;
shoot_screens.mjs then turns them into poster/assets/s1..s5.png. Sample data only
(TEST1 / TEST-101 / std1..std10, obviously fake student numbers): nothing is read from
or written to the database.

    venv/Scripts/python.exe poster/tools/render_screens.py
"""
import datetime as dt
import os
import re
import sys
import urllib.parse
from pathlib import Path

from flask import Flask, render_template, session

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "poster" / ".build" / "screens"
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from app.routes import admin, api_checkin, auth, student, teacher  # noqa: E402
from app.routes.student import board_hero, thai_day_label, today_board  # noqa: E402
from app.routes.teacher import live_counts, order_roster  # noqa: E402

web = Flask("app", template_folder=str(ROOT / "app/templates"), static_folder=str(ROOT / "app/static"))
web.config.update(SECRET_KEY="poster", CHECKIN_SESSION_CODE=False, CHECKIN_PROXIMITY_METHOD="broadcast",
                  CHECKIN_LIVENESS="passive", LINE_BEACON_ENABLED=False, CLASS_ON_TIME_MINUTES=15,
                  CLASS_AUTO_OPEN_AFTER_MINUTES=15, CLASS_EARLY_OPEN_MINUTES=15, CLASS_ON_TIME_MAX_MINUTES=60,
                  CLASS_OPEN_MODE="teacher")
for bp in (auth.auth_bp, student.student_bp, teacher.teacher_bp, admin.admin_bp, api_checkin.api_checkin_bp):
    web.register_blueprint(bp)
try:
    from app.services.thai_dates import thai_date
    web.jinja_env.filters["thai_date"] = thai_date
except Exception:
    pass

TH = dt.timezone(dt.timedelta(hours=7))


def thai_time(v, fmt="%H:%M"):
    if not v:
        return ""
    if isinstance(v, str):
        v = dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
    return v.astimezone(TH).strftime(fmt)


web.jinja_env.filters["thai_time"] = thai_time


def utc(h, m):
    return dt.datetime(2026, 11, 20, h, m, tzinfo=TH).astimezone(dt.timezone.utc).isoformat()


# Student home: TEST1 open now, TEST2 done this morning, TEST3 later.
now_th = dt.datetime(2026, 11, 20, 10, 3, tzinfo=TH)
room = {"room_name": "TEST-101"}
sessions = [
    {"id": "s0", "courses": {"code": "TEST2", "name": "Test class 2"}, "beacons": room, "start_time": utc(8, 0),
     "is_open": False, "end_time": utc(9, 50), "opened_at": utc(8, 0), "present_minutes": 15},
    {"id": "s1", "courses": {"code": "TEST1", "name": "Test class 1"}, "beacons": room, "start_time": utc(10, 0),
     "is_open": True, "end_time": None, "opened_at": utc(10, 0), "present_minutes": 15},
    {"id": "s2", "courses": {"code": "TEST3", "name": "Test class 3"}, "beacons": room, "start_time": utc(13, 0),
     "is_open": False, "end_time": None},
]
board = today_board(sessions, [{"session_id": "s0", "status": "present", "check_in_at": utc(8, 1)}], now_th, web.config)

# Teacher's live view: 10 students, 6 on time, 1 late, 3 not yet.
course = {"id": "c1", "code": "TEST1", "name": "Test class 1", "teacher_id": "t1"}
sess = {"id": "s1", "title": "TEST1", "courses": course, "beacons": room, "is_open": True, "end_time": None,
        "start_time": utc(10, 0), "opened_at": utc(10, 0), "present_minutes": 15, "on_time_until": utc(10, 15),
        "course_id": "c1"}
students = [{"student_id": f"u{i}", "users": {"id": f"u{i}", "full_name": f"std{i}", "student_id": f"00000000{i:02d}",
                                              "email": f"std{i}@example.test"}} for i in range(1, 11)]
checked = {"u1": ("present", utc(10, 1)), "u2": ("present", utc(10, 1)), "u3": ("present", utc(10, 1)),
           "u4": ("present", utc(10, 2)), "u5": ("present", utc(10, 2)), "u6": ("present", utc(10, 2)),
           "u8": ("late", utc(10, 17))}
users = {s["student_id"]: s["users"] for s in students}
attendance = [{"student_id": sid, "status": st, "check_in_at": t, "users": users[sid]} for sid, (st, t) in checked.items()]
att_map = {a["student_id"]: a for a in attendance}

# Camera: a plain silhouette instead of a person (no real face on the poster).
SILHOUETTE = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 300 400' preserveAspectRatio='xMidYMid slice'>"
              "<defs><linearGradient id='b' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#5d7091'/>"
              "<stop offset='1' stop-color='#1f2a3f'/></linearGradient></defs>"
              "<rect width='300' height='400' fill='url(#b)'/>"
              "<ellipse cx='150' cy='178' rx='60' ry='76' fill='#c3cddc'/>"
              "<path d='M38 400 C 46 312, 96 282, 150 282 C 204 282, 254 312, 262 400 Z' fill='#93a3bb'/></svg>")
SILHOUETTE_URL = "data:image/svg+xml," + urllib.parse.quote(SILHOUETTE, safe="/:=,.()")
CHECK = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
         'stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path class="draw" d="M7.5 12.5l3 3 6-6.5"/></svg>')

checkin = {"session_data": sess, "already_checked": False, "ios_warning": False}
SCREENS = {
    "s1-home": ("student/dashboard.html",
                {"enrolled": True, "needs_reenroll": False, "board": board, "hero": board_hero(board),
                 "today_label": thai_day_label(now_th), "board_states": {r["id"]: r["state"] for r in board},
                 "board_starts": []},
                "", "document.querySelector('[data-countdown]').textContent='12 นาที';"),
    "s2-scan": ("student/checkin.html", checkin, "#stepBroadcastRoom{display:block!important}",
                "document.getElementById('broadcastStatus').textContent='กำลังหาสัญญาณห้องเรียน...';"
                "document.getElementById('broadcastHint')?.removeAttribute('hidden');"),
    "s3-camera": ("student/checkin.html", checkin,
                  "#stepVerify{display:block!important} #stepBroadcastRoom{display:none!important}",
                  "document.getElementById('dot1').classList.add('active','done');"
                  "document.getElementById('dot2').classList.add('active');"
                  "document.getElementById('verifyStatus').textContent='✓ พบใบหน้า — กรุณานิ่งสักครู่...';"
                  "document.getElementById('checkinStageTitle').textContent='ยืนยันตัวตนด้วยใบหน้า';"
                  "const help=document.getElementById('checkinStageHelp');"
                  "if(help)help.textContent='จัดใบหน้าในกรอบ ระบบจะถ่ายภาพและเช็คชื่อให้อัตโนมัติ';"
                  "document.body.classList.add('ci-focus');"
                  "document.getElementById('faceGuideVerify')?.classList.add('ok');"
                  "const ring=document.getElementById('faceProgressVerify');if(ring)ring.style.strokeDashoffset='35';"
                  "document.getElementById('videoVerify').style.background='url(\"" + SILHOUETTE_URL + "\") center/cover';"),
    "s4-done": ("student/checkin.html", checkin,
                "#stepDone{display:block!important} #stepBroadcastRoom{display:none!important} #doneLoadingView{display:none} "
                "#doneResultView{display:block!important} #doneRetry{display:none}",
                "for(const i of [1,2,3]){document.getElementById('dot'+i).classList.add('active','done')}"
                "const band=document.getElementById('checkinBand');if(band)band.dataset.state='boarded';"
                "document.getElementById('checkinStageTitle').textContent='เช็คชื่อแล้ว · มาเรียน';"
                "const icon=document.getElementById('doneIcon');icon.innerHTML=" + repr(CHECK) + ";icon.dataset.tone='go';"
                "const title=document.getElementById('doneTitle');title.textContent='10:02';title.classList.add('is-time');"
                "document.getElementById('doneMsg').textContent='บันทึกเวลาเช็คชื่อแล้ว ไม่ต้องทำอะไรเพิ่ม';"),
    "s5-teacher": ("teacher/session_view.html",
                   {"sess": sess, "attendance": attendance, "all_students": order_roster(students, att_map, True),
                    "att_map": att_map, "counts": live_counts(attendance, len(students)), "photos": {}},
                   "", ""),
}

OUT.mkdir(parents=True, exist_ok=True)
static = (ROOT / "app" / "static").as_uri()
for name, (template, context, css, js) in SCREENS.items():
    role = "teacher" if template.startswith("teacher/") else "student"
    with web.test_request_context("/screen"):
        session.update({"user_role": role, "user_id": "x", "csrf_token": "poster",
                        "user_name": "std1" if role == "student" else "อาจารย์ ทดสอบ"})
        html = render_template(template, **context)
    html = re.sub(r"<script[^>]*src=[^>]*></script>", "", html)                       # no app scripts
    html = re.sub(r"<script(?: [^>]*)?>(?:(?!</script>).)*?</script>", "", html, flags=re.S)
    html = html.replace('href="/static/', f'href="{static}/').replace('src="/static/', f'src="{static}/')
    html = html.replace("</head>", f"<style>{css}</style></head>").replace("</body>", f"<script>{js}</script></body>")
    (OUT / f"{name}.html").write_text(html, encoding="utf-8")
    print("wrote", OUT / f"{name}.html")
