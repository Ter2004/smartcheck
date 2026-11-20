"""HTTP load test of the real check-in: N students at once, through the real URL.

Every request goes the whole way a phone's does: HTTPS (ngrok) -> Flask ->
/api/checkin/proximity (board code, HMAC, sightings in Supabase) ->
/api/checkin (frame validation, SCRFD, Fasnet, ONNX anti-spoof, ArcFace,
3D-68, Supabase reads + attendance write) -> response. Nothing is mocked and
no threshold is changed; the test accounts simply have real face templates.

Test data (owner decision 2026-11-20, option ก): a test teacher, course, room
board and 30 test students in the SAME Supabase project, removed by `cleanup`.
Faces are public LFW photos (.build/datasets/lfw), never the people in dataset/,
so the test templates cannot collide with a real student in the 1:N check.
The test board is inactive (is_active=false) so the scheduler never picks it as a
default board, and the test course has no schedule, so no class is opened,
closed or pushed by the scheduler.

Usage (project venv, repo root):
    venv\\Scripts\\python.exe scripts\\loadtest_checkin.py prepare     # pick 30 LFW people that pass locally
    venv\\Scripts\\python.exe scripts\\loadtest_checkin.py seed        # create the test data (Supabase)
    venv\\Scripts\\python.exe scripts\\loadtest_checkin.py run --url https://HOST --sizes 1,5,10,20,30 --rounds 10
    venv\\Scripts\\python.exe scripts\\loadtest_checkin.py cleanup     # delete everything seed created

State (ids, test passwords, probe images) is kept in .build/loadtest/ (ignored by git).
Rate limits are the real ones (5 check-ins per minute per student), so rounds are
spaced by --gap seconds (default 15). Each round first deletes the test session's
attendance rows, so every round is a first check-in (no duplicate shortcut).
"""
import argparse
import base64
import json
import re
import secrets
import statistics
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
STATE_DIR = ROOT / ".build" / "loadtest"
PREP = STATE_DIR / "prepared.json"
STATE = STATE_DIR / "state.json"
LFW = ROOT / ".build" / "datasets" / "lfw" / "lfw"
ROOM = "LTPERF"                     # test board's room code (<= 8 ASCII)
EMAIL = "loadtest-{:02d}@smartcheck-loadtest.example.com"
TEACHER_EMAIL = "loadtest-teacher@smartcheck-loadtest.example.com"
FRAME_W, FRAME_H = 640, 480         # what the phone sends (CheckinFlow.CAMERA)
BURST_W, BURST_H = 320, 240         # CheckinFlow.BURST_W/H
JPEG_Q = 85                         # toDataURL('image/jpeg', 0.85)


def app_context():
    from app import create_app
    app = create_app()
    ctx = app.app_context()
    ctx.push()
    return app


def to_frame(img):
    """An LFW photo (250x250) as a phone camera frame: 640x480, face centred."""
    scale = FRAME_H / img.shape[0]
    face = cv2.resize(img, (round(img.shape[1] * scale), FRAME_H), interpolation=cv2.INTER_CUBIC)
    pad = (FRAME_W - face.shape[1]) // 2
    return cv2.copyMakeBorder(face, 0, 0, pad, FRAME_W - face.shape[1] - pad, cv2.BORDER_REPLICATE)


def jpeg_b64(img, size=None):
    if size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


# ─── prepare: no database ────────────────────────────────────────────────────

def prepare(count):
    """Pick people whose probe passes validation, anti-spoof and matching on this code."""
    app = app_context()
    from app.services import face_engine as fe
    from app.services.face_service import combined_spoof_score, server_validate_frame, _decode_image
    threshold = float(app.config["ARCFACE_MATCH_THRESHOLD"])
    fe.warm_up()
    people, tried = [], 0
    for person in sorted(p for p in LFW.iterdir() if p.is_dir()):
        files = sorted(person.glob("*.jpg"))
        if len(files) < 4:
            continue
        tried += 1
        try:
            templates = []
            for f in files[:3]:
                face = fe.analyze(to_frame(cv2.imread(str(f))))
                templates.append({"embedding": [float(v) for v in face["embedding"]],
                                  "det_score": round(face["det_score"], 4), "face_px": face["face_px"],
                                  "yaw_deg": round(face["yaw_deg"], 1), "pose": "frontal"})
            frame = to_frame(cv2.imread(str(files[3])))
            probe = jpeg_b64(frame)
            if not server_validate_frame(probe)["valid"]:
                continue
            decoded = _decode_image(probe)        # exactly what the server will see
            shared = {}
            spoof = combined_spoof_score(decoded, detection_out=shared)
            if not spoof.get("is_real"):
                continue
            live = fe.analyze(decoded, detection=shared.get("detection"))["embedding"]
            score = max(float(live @ np.asarray(t["embedding"], dtype=np.float32)) for t in templates)
            if score < threshold:
                continue
        except Exception as error:   # no face / two faces: try the next person
            print(f"  skip {person.name}: {type(error).__name__}")
            continue
        h, w = frame.shape[:2]
        burst = [jpeg_b64(frame[dy:h - 8 + dy, dx:w - 8 + dx], (BURST_W, BURST_H))
                 for dx, dy in ((0, 0), (4, 4), (8, 8))]
        people.append({"name": person.name, "templates": templates, "probe": probe, "burst": burst,
                       "local_score": round(score, 4)})
        print(f"  ok {person.name}: score {score:.3f}  probe {len(probe) * 3 // 4 // 1024} KB")
        if len(people) == count:
            break
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    PREP.write_text(json.dumps({"threshold": threshold, "people": people}), encoding="utf-8")
    print(f"{len(people)} people ready (tried {tried}) -> {PREP}")


# ─── seed / cleanup: Supabase, test rows only ────────────────────────────────

def _auth_user(client, email, password):
    res = client.auth.admin.create_user({"email": email, "password": password, "email_confirm": True})
    return str(res.user.id)


def seed():
    if STATE.exists():
        sys.exit(f"{STATE} exists: run cleanup first (or delete it if the rows are already gone).")
    prep = json.loads(PREP.read_text(encoding="utf-8"))
    app = app_context()
    from app import supabase_admin as db
    from app.services import face_engine as fe, face_store
    from app.services.security_service import compute_template_integrity_hash
    model_version = fe.model_version()
    salt = app.config["EMBEDDING_INTEGRITY_SALT"]
    state = {"created_at": datetime.now(timezone.utc).isoformat(), "students": []}

    def save():
        STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")

    save()   # written as we go, so cleanup can remove a partial seed
    state["teacher_id"] = _auth_user(db, TEACHER_EMAIL, secrets.token_urlsafe(18))
    save()
    db.table("users").insert({"id": state["teacher_id"], "email": TEACHER_EMAIL, "full_name": "Load test teacher",
                              "role": "teacher", "must_change_password": False}).execute()
    secret = secrets.token_hex(32)
    beacon = db.table("beacons").insert({
        "uuid": str(uuid.uuid4()), "major": 0, "minor": 0, "room_name": "LOADTEST (ลบได้)",
        "is_active": False, "ble_room_code": ROOM, "ble_secret": secret}).execute().data[0]
    state["beacon_id"], state["ble_secret"] = beacon["id"], secret
    save()
    course = db.table("courses").insert({
        "code": "LT-PERF", "name": "Load test (ลบได้)", "teacher_id": state["teacher_id"],
        "semester": "loadtest", "is_active": False}).execute().data[0]
    state["course_id"] = course["id"]
    save()
    for i, person in enumerate(prep["people"], start=1):
        email, password = EMAIL.format(i), secrets.token_urlsafe(18)
        uid = _auth_user(db, email, password)
        state["students"].append({"id": uid, "email": email, "password": password, "person": person["name"]})
        save()
        db.table("users").insert({"id": uid, "email": email, "full_name": f"Load test {i:02d}",
                                  "role": "student", "student_id": f"LT{i:04d}",
                                  "must_change_password": False}).execute()
        db.table("course_enrollments").insert({"course_id": state["course_id"], "student_id": uid}).execute()
        consent = db.table("consent_logs").insert({
            "user_id": uid, "consent_type": "biometric_enrollment", "consent_given": True,
            "consent_version": "loadtest", "ip_address": "loadtest", "user_agent": "loadtest"}).execute().data[0]
        templates = person["templates"]
        integrity = compute_template_integrity_hash(uid, model_version, [t["embedding"] for t in templates], salt)
        face_store.complete_enrollment(db, uid, model_version, consent["id"], integrity, None, templates)
        print(f"  student {i:02d} {person['name']}")
    print(f"seeded {len(state['students'])} students -> {STATE}")


def cleanup():
    state = json.loads(STATE.read_text(encoding="utf-8"))
    app_context()
    from app import supabase_admin as db
    ids = [s["id"] for s in state.get("students", [])]
    people = ids + ([state["teacher_id"]] if state.get("teacher_id") else [])

    def step(label, fn):
        try:
            fn()
            print(f"  ok   {label}")
        except Exception as error:
            print(f"  FAIL {label}: {type(error).__name__}: {str(error)[:160]}")

    if state.get("course_id"):
        sessions = db.table("sessions").select("id").eq("course_id", state["course_id"]).execute().data or []
        for s in sessions:
            step(f"attendance of session {s['id']}", lambda s=s: db.table("attendance").delete().eq("session_id", s["id"]).execute())
        step("sessions", lambda: db.table("sessions").delete().eq("course_id", state["course_id"]).execute())
        step("course_enrollments", lambda: db.table("course_enrollments").delete().eq("course_id", state["course_id"]).execute())
    if state.get("beacon_id"):
        step("broadcast_sightings", lambda: db.table("broadcast_sightings").delete().eq("beacon_id", state["beacon_id"]).execute())
    for uid in ids:
        step(f"face enrollment {uid}", lambda uid=uid: db.table("face_enrollments").delete().eq("student_id", uid).execute())
    if people:
        step("consent_logs", lambda: db.table("consent_logs").delete().in_("user_id", people).execute())
        step("audit_logs", lambda: db.table("audit_logs").delete().in_("actor_id", people).execute())
    if state.get("course_id"):
        step("course", lambda: db.table("courses").delete().eq("id", state["course_id"]).execute())
    if state.get("beacon_id"):
        step("beacon", lambda: db.table("beacons").delete().eq("id", state["beacon_id"]).execute())
    for uid in people:
        step(f"users row {uid}", lambda uid=uid: db.table("users").delete().eq("id", uid).execute())
        step(f"auth user {uid}", lambda uid=uid: db.auth.admin.delete_user(uid))
    done = STATE.with_name(f"state-cleaned-{int(time.time())}.json")
    STATE.rename(done)
    print(f"state moved to {done.name} (check the FAIL lines above, if any)")


# ─── run: real HTTP ──────────────────────────────────────────────────────────

CSRF = re.compile(r'<meta name="csrf-token" content="([^"]+)"')
SERVER_TIMING = re.compile(r"(?:^|,)\s*checkin;dur=([\d.]+)")


def login(base, student):
    import requests
    s = requests.Session()
    s.headers["ngrok-skip-browser-warning"] = "1"
    r = s.post(f"{base}/login", data={"email": student["email"], "password": student["password"]}, timeout=30)
    for page in ("/student/checkin", "/student/dashboard", "/student/"):
        m = CSRF.search(r.text)
        if m:
            break
        r = s.get(base + page, timeout=30)
    m = CSRF.search(r.text)
    if not m:
        raise RuntimeError(f"login failed for {student['email']} (HTTP {r.status_code}, {r.url})")
    s.headers["X-CSRF-Token"] = m.group(1)
    return s


def one_checkin(base, sess, session_id, payload_hex, person, out, barrier):
    rid = uuid.uuid4().hex
    rec = {"rid": rid}
    barrier.wait()
    t0 = time.perf_counter()
    try:
        r1 = sess.post(f"{base}/api/checkin/proximity", timeout=120,
                       json={"session_id": session_id, "room_code": ROOM, "broadcast_payload": payload_hex})
        t1 = time.perf_counter()
        rec.update(prox_status=r1.status_code, prox_ms=(t1 - t0) * 1000)
        receipt = r1.json().get("proximity_receipt") if r1.headers.get("content-type", "").startswith("application/json") else None
        if r1.status_code != 200 or not receipt:
            rec["error"] = f"proximity {r1.status_code}"
            return
        body = {"session_id": session_id, "room_code": ROOM, "proximity_receipt": receipt,
                "liveness_action": "passive", "liveness_pass": True,
                "face_image": person["probe"], "face_images": person["burst"], "client_timing": None}
        rec["body_bytes"] = len(json.dumps(body))
        r2 = sess.post(f"{base}/api/checkin", json=body, timeout=180, headers={"X-Client-Request-ID": rid})
        t2 = time.perf_counter()
        m = SERVER_TIMING.search(r2.headers.get("Server-Timing", ""))
        j = r2.json() if r2.headers.get("content-type", "").startswith("application/json") else {}
        rec.update(status=r2.status_code, ok=bool(j.get("ok")), checkin_ms=(t2 - t1) * 1000,
                   server_ms=float(m.group(1)) if m else None, total_ms=(t2 - t0) * 1000,
                   error=None if j.get("ok") else (j.get("error") or f"HTTP {r2.status_code}"))
    except Exception as error:
        rec["error"] = f"{type(error).__name__}: {str(error)[:120]}"
    finally:
        out.append(rec)


def pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else float("nan")


def run(base, sizes, rounds, gap, label):
    from app.services import broadcast_beacon
    state = json.loads(STATE.read_text(encoding="utf-8"))
    prep = {p["name"]: p for p in json.loads(PREP.read_text(encoding="utf-8"))["people"]}
    app_context()
    from app import supabase_admin as db
    base = base.rstrip("/")
    n_max = max(sizes)
    students = state["students"][:n_max]
    print(f"logging in {len(students)} test students at {base} ...")
    sessions = []
    for st in students:
        sessions.append(login(base, st))
        time.sleep(0.7)          # stay under the 100/min login limit per address
    now = datetime.now(timezone.utc)
    test_session = db.table("sessions").insert({
        "course_id": state["course_id"], "beacon_id": state["beacon_id"], "title": f"LOADTEST {label}",
        "start_time": now.isoformat(), "is_open": True, "opened_at": now.isoformat()}).execute().data[0]["id"]
    print(f"test session {test_session}")
    results = {"label": label, "url": base, "started": now.isoformat(), "rounds": []}
    out_file = STATE_DIR / f"results-{label}-{int(time.time())}.json"
    try:
        for n in sizes:
            for r in range(rounds):
                db.table("attendance").delete().eq("session_id", test_session).execute()
                counter = int(time.time() // 5)
                payload_hex = broadcast_beacon.payload(state["ble_secret"], ROOM, counter).hex().upper()
                out, barrier = [], threading.Barrier(n)
                threads = [threading.Thread(target=one_checkin, args=(base, sessions[i], test_session, payload_hex,
                                                                      prep[students[i]["person"]], out, barrier))
                           for i in range(n)]
                started = time.perf_counter()
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                wall = (time.perf_counter() - started) * 1000
                ok = [x for x in out if x.get("ok")]
                results["rounds"].append({"n": n, "round": r, "wall_ms": wall, "requests": out})
                out_file.write_text(json.dumps(results, indent=1), encoding="utf-8")
                errors = sorted({x.get("error") for x in out if not x.get("ok")} - {None})
                print(f"  n={n:2d} round {r + 1:2d}: ok {len(ok)}/{n}  last {max((x.get('total_ms', 0) for x in out), default=0) / 1000:5.2f} s"
                      + (f"  errors {errors}" if errors else ""))
                time.sleep(gap)
    finally:
        db.table("attendance").delete().eq("session_id", test_session).execute()
        db.table("sessions").update({"is_open": False, "end_time": datetime.now(timezone.utc).isoformat()}) \
          .eq("id", test_session).execute()
    summarize(results)
    print(f"raw results -> {out_file}")


def summarize(results):
    print(f"\n{results['label']}  {results['url']}")
    print("   n | ok/total | last done: mean / max s | total p50 / p95 s | checkin p50 / p95 s | server p50 / p95 s | network+upload p50 s")
    by_n = {}
    for rnd in results["rounds"]:
        by_n.setdefault(rnd["n"], []).append(rnd)
    for n, rnds in sorted(by_n.items()):
        reqs = [x for rnd in rnds for x in rnd["requests"]]
        ok = [x for x in reqs if x.get("ok")]
        last = [max((x.get("total_ms", 0) for x in rnd["requests"]), default=0) / 1000 for rnd in rnds]
        tot = [x["total_ms"] / 1000 for x in ok]
        chk = [x["checkin_ms"] / 1000 for x in ok]
        srv = [x["server_ms"] / 1000 for x in ok if x.get("server_ms") is not None]
        net = [(x["checkin_ms"] - x["server_ms"]) / 1000 for x in ok if x.get("server_ms") is not None]
        print(f"{n:4d} | {len(ok):3d}/{len(reqs):3d}  | {statistics.mean(last):6.2f} / {max(last):6.2f}       |"
              f" {pct(tot, .5):5.2f} / {pct(tot, .95):5.2f}     | {pct(chk, .5):5.2f} / {pct(chk, .95):5.2f}       |"
              f" {pct(srv, .5):5.2f} / {pct(srv, .95):5.2f}      | {pct(net, .5):5.2f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--count", type=int, default=30)
    sub.add_parser("seed")
    sub.add_parser("cleanup")
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--sizes", default="1,5,10,20,30")
    r.add_argument("--rounds", type=int, default=10)
    r.add_argument("--gap", type=float, default=15.0)
    r.add_argument("--label", default="run")
    s = sub.add_parser("summary"); s.add_argument("file")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args.count)
    elif args.cmd == "seed":
        seed()
    elif args.cmd == "cleanup":
        cleanup()
    elif args.cmd == "run":
        run(args.url, [int(x) for x in args.sizes.split(",")], args.rounds, args.gap, args.label)
    else:
        summarize(json.loads(Path(args.file).read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
