import logging
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from datetime import datetime, timezone
from dateutil import parser as dtparser
from flask import Blueprint, request, jsonify, session, current_app, g
from app.routes.auth import login_required, role_required
from app import supabase_admin

from app.services.request_audit import RequestLogger, audited_checkin, event, reject, stage
_log = RequestLogger(logging.getLogger("smartcheck.checkin"), {})
from app.services.face_service import (
    combined_spoof_score, is_system_failure,
    _decode_image, server_validate_frame,
)
from app.services.security_service import (
    verify_device_token_details, csrf_protect,
)
from app.services.esp32_totp import verify_code
from app.services import ble_challenge, class_open, proximity_receipt, single_use
from app.services.liveness_challenge import (
    new_challenge as new_liveness_challenge, verify as verify_liveness,
    CHALLENGE_TTL_S as LIVENESS_CHALLENGE_TTL_S, CHECKIN_ACTIONS,
)
from app import limiter as _limiter

api_checkin_bp = Blueprint("api_checkin", __name__)

# Database reads a check-in needs later (device, enrollment, duplicate) run here
# while the anti-spoof models work, instead of one after another afterwards.
from app.services.request_performance import ContextPool   # noqa: E402
_read_pool = ContextPool(ThreadPoolExecutor(max_workers=8, thread_name_prefix="checkin-read"))


def _prefetch_reads(student_id, session_id):
    from app.services import face_store
    client = supabase_admin
    return {
        "user": _read_pool.submit(lambda: client.table("users").select("device_id")
                                  .eq("id", student_id).maybe_single().execute()),
        "enrollment": _read_pool.submit(face_store.load_enrollment, client, student_id),
        "duplicate": _read_pool.submit(lambda: client.table("attendance").select("id, status")
                                       .eq("session_id", session_id).eq("student_id", student_id)
                                       .limit(1).execute()),
    }

@api_checkin_bp.route("/api/checkin", methods=["POST"])
@audited_checkin
@login_required
@role_required("student")
@_limiter.limit("5 per minute")
@csrf_protect
def checkin():
    # TEMP PERF: instrumentation for docs/review/06-performance.md — remove after measurement
    _t0 = time.perf_counter()
    _perf = {}
    student_id = session["user_id"]
    data = request.get_json()

    if not isinstance(data, dict) or not data:
        reject("payload_empty")
        return jsonify({"ok": False, "error": "ไม่พบข้อมูล"}), 400

    session_id      = data.get("session_id")
    liveness_action = data.get("liveness_action", "") or ""
    face_image      = data.get("face_image")

    # Phone-side step times for the speed report: logged only, never trusted for a decision.
    _CLIENT_TIMING_KEYS = ("page_ms", "scan_ms", "first_ms", "capture_ms", "camera_ms", "face_ms", "frames", "resets")
    timing = data.get("client_timing")
    if isinstance(timing, dict):
        clean = {k: int(timing[k]) for k in _CLIENT_TIMING_KEYS
                 if isinstance(timing.get(k), (int, float)) and not isinstance(timing.get(k), bool)
                 and 0 <= timing[k] < 600_000}
        _log.info("[CLIENT] page=%sms scan=%sms first=%sms capture=%sms camera=%sms face=%sms frames=%s resets=%s",
                  *(clean.get(k) for k in _CLIENT_TIMING_KEYS))

    receipt_error = _verify_receipt(data)
    if receipt_error is not None:
        return receipt_error

    # M7: whitelist liveness_action — reject arbitrary strings
    _ALLOWED_LIVENESS_ACTIONS = {"passive", "turn_left", "head_turn"}
    if not isinstance(liveness_action, str) or liveness_action not in _ALLOWED_LIVENESS_ACTIONS:
        reject("liveness_action_invalid", received=data.get("liveness_action"))
        return jsonify({"ok": False, "error": "ข้อมูลไม่ถูกต้อง"}), 400
    # The client chooses liveness_action, so in head_turn mode anything else is
    # refused; otherwise a still photo could be submitted as "passive".
    if current_app.config.get("CHECKIN_LIVENESS", "head_turn") == "head_turn" \
            and liveness_action != "head_turn":
        reject("liveness_challenge_required", received=liveness_action)
        return jsonify({"ok": False, "retry_face": True,
                        "error": "กรุณาทำตามคำสั่งหันหน้าก่อนเช็คชื่อ — กดลองใหม่"}), 400

    if not all([session_id, face_image]):
        reject("required_fields_missing")
        return jsonify({"ok": False, "error": "ข้อมูลไม่ครบ"}), 400

    # ─── 0. Device token verification (Sprint 1B) — cheapest check first ──────
    authorization = request.headers.get("Authorization", "").strip()
    parts = authorization.split(None, 1)
    bare_scheme = parts == ["DeviceToken"]
    raw_token = "" if bare_scheme else (parts[1] if len(parts) == 2 and parts[0] == "DeviceToken" else authorization)
    device_payload, token_reason = verify_device_token_details(raw_token, current_app.config["SECRET_KEY"])
    if bare_scheme:
        event("device_token_bare_scheme", "absent")
    elif not raw_token:
        event("device_token", "absent")
    elif device_payload is None:
        # DT-2: a token that fails verification counts as no token, not as grounds
        # for rejection. Sending no Authorization header at all already lands on the
        # same path (untrusted -> NEW_DEVICE_THRESHOLD), so a 403 blocks nothing an
        # attacker cannot sidestep, while locking out real users whose token expired
        # (max_age_days=120) or was signed before a SECRET_KEY rotation.
        event("device_token", "untrusted", reason=token_reason)
    else:
        event("device_token", "pass")
    if device_payload is not None and device_payload.get("uid") != student_id:
        # DT-2: a token owned by another account is untrusted, not rejected — the
        # real case is one browser shared by two students, where a 403 would stop
        # the second one from checking in at all.
        event("device_token_user_mismatch", "untrusted")
        device_payload = None
    # device_payload=None + no raw_token = legacy / first check-in — allowed
    _perf["validate"] = round((time.perf_counter() - _t0) * 1000, 2); _t1 = time.perf_counter()

    try:
        sess, eligibility_error = _eligible(data)
    except Exception as error:
        reject("proximity_verifier_error", exception_type=type(error).__name__)
        return jsonify(ok=False, error=_receipt_message("proximity_verifier_error"), retry_room_code=True), 503
    if eligibility_error is not None:
        return eligibility_error

    # ─── 1b. Zero-trust frame validation (Sprint 2A) ─────────────────────────
    frame_check = server_validate_frame(face_image)
    if not frame_check["valid"]:
        _log.info(f"[FRAME_VALIDATE] fail reason={frame_check['reason']} meta={frame_check['metadata']}")
        reject("frame_invalid")
        return jsonify({
            "ok":        False,
            "error":     "รูปภาพไม่ถูกต้อง — กรุณาถ่ายใหม่อีกครั้ง",
            "retry_face": True,
        }), 400

    _perf["session"] = round((time.perf_counter() - _t1) * 1000, 2)
    reads = _prefetch_reads(student_id, session_id)

    antispoof_pass = False

    # ─── 4a. Decode the frame ─────────────────────────────────────────────────
    try:
        raw_frame = _decode_image(face_image)
    except Exception as error:
        reject("frame_decode_error", exception_type=type(error).__name__)
        return jsonify(ok=False, error="\u0e44\u0e21\u0e48\u0e2a\u0e32\u0e21\u0e32\u0e23\u0e16\u0e2d\u0e48\u0e32\u0e19\u0e20\u0e32\u0e1e\u0e44\u0e14\u0e49 \u0e01\u0e23\u0e38\u0e13\u0e32\u0e16\u0e48\u0e32\u0e22\u0e43\u0e2b\u0e21\u0e48", retry_face=True), 400
    # Moiré and screen-texture FFT layers were removed: they separated live from
    # spoof no better than chance (AUC 0.50/0.53 on 2,000 CelebA-Spoof crops,
    # docs/evidence/eval-2026-09-30; FRR-1/F-15 in docs/review/10-moire-frr-investigation.md).
    _t6 = time.perf_counter()

    # ─── 4a-3. Temporal variance (uncalibrated audit only) ─
    face_images_list = data.get("face_images")
    try:
        if not isinstance(face_images_list, list) or len(face_images_list) < 2:
            raise ValueError("not enough submitted temporal frames")
        frames_gray = []
        for img_b64 in face_images_list[-3:]:
            try:
                # Same size/format gate as face_image before anything is decoded.
                frame_check = server_validate_frame(img_b64)
                if not frame_check["valid"]:
                    event("temporal_frame", "invalid_log_only", reason=frame_check["reason"], decision="log_only")
                    continue
                frame_bgr = _decode_image(img_b64)
                gray = cv2.resize(
                    cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY),
                    (64, 64)
                )
                frames_gray.append(gray.astype(np.float32))
            except Exception as error:
                event("temporal_frame", "error_log_only", exception_type=type(error).__name__, decision="log_only")
                continue
        if len(frames_gray) >= 2:
            stack = np.stack(frames_gray, axis=0)
            temporal_var = float(np.mean(np.std(stack, axis=0)))
            event("temporal", "measured_log_only", variance=round(temporal_var, 3),
                  frames=len(frames_gray), reference_threshold=4.0, decision="log_only")
        else:
            raise ValueError("not enough valid temporal frames")
    except Exception as temp_err:
        event("temporal", "error_log_only", exception_type=type(temp_err).__name__, decision="log_only", reference_threshold=4.0)
    _perf["temporal"] = round((time.perf_counter() - _t6) * 1000, 2); _t7 = time.perf_counter()

    # ─── 4b. Anti-spoofing via MiniFASNet ────────────────────────────────────
    # Fasnet's face detection is kept and reused by ArcFace below (SCRFD runs once).
    face_detection = {}
    try:
        with stage("antispoof"):
            spoof_result = combined_spoof_score(raw_frame, detection_out=face_detection)
        is_real = spoof_result["is_real"]
        _spoof_timings = spoof_result.get("timings", {})
        _perf["fasnet"] = _spoof_timings.get("fasnet_ms", 0.0)
        _perf["onnx"]   = _spoof_timings.get("onnx_ms", 0.0)
        if not is_real:
            if is_system_failure(spoof_result):
                # F-16 (docs/review/10-moire-frr-investigation.md §16): Fasnet (or all
                # voting layers) failed to run — this is an infra failure, not a spoof
                # determination. Retaking the photo can't fix it, so don't tell the
                # user "spoof detected".
                _log.error(f"[ANTISPOOF] system failure, not a spoof determination — "
                           f"disagreements={spoof_result.get('disagreements')}")
                reject("antispoof_unavailable")
                return jsonify({
                    "ok": False,
                    "error": "ระบบตรวจสอบใบหน้าขัดข้องชั่วคราว กรุณาลองใหม่อีกครั้ง หรือแจ้งเจ้าหน้าที่หากยังพบปัญหา",
                    "retry_face": True,
                }), 503
            if spoof_result.get("retry_capture"):
                # FRR-2: Fasnet found no face (dim light, face off-centre). Not a
                # spoof verdict, so do not tell the student a photo was detected.
                reject("face_not_detected")
                return jsonify({
                    "ok": False,
                    "error": "ไม่พบใบหน้าชัดเจน กรุณามองตรง จัดหน้าให้อยู่กลางกรอบ และเพิ่มแสงด้านหน้า",
                    "retry_face": True,
                }), 400
            reject("spoof_detected")
            return jsonify({
                "ok": False,
                "error": "ตรวจพบรูปถ่ายหรือหน้าจอ — กรุณาใช้ใบหน้าจริงเท่านั้น",
                "spoof": True,
                "retry_face": True,
            }), 400
        antispoof_pass = True
    except Exception as e:
        _log.error(f"[ANTISPOOF] check error (fail-close): {type(e).__name__}")
        reject("antispoof_error")
        return jsonify({
            "ok": False,
            "error": "ไม่สามารถตรวจสอบใบหน้าได้ — กรุณาถ่ายใหม่อีกครั้ง",
            "retry_face": True,
        }), 400

    # ─── 4c. Server-verified head turn ───────────────────────────────────────
    # face_image is the frontal frame of the challenge, so the face matched below
    # is the one the turn frames show. One attempt per challenge.
    if liveness_action == "head_turn":
        challenge   = session.pop("checkin_liveness_challenge", None)
        if challenge and not single_use.claim("liveness", challenge.get("nonce"), LIVENESS_CHALLENGE_TTL_S + 5):
            challenge = None        # already used by a request sent at the same moment
        turn_frames = data.get("liveness_turn_frames")
        after_frame = data.get("liveness_after")
        retry_turn  = "ตรวจท่าทางหันหน้าไม่ผ่าน — กดลองใหม่แล้วหันหน้าตามคำสั่ง"
        if (not isinstance(turn_frames, list) or not 1 <= len(turn_frames) <= 2
                or not all(isinstance(f, str) and f for f in turn_frames + [after_frame])):
            reject("liveness_frames_invalid")
            return jsonify({"ok": False, "error": retry_turn, "retry_face": True}), 400
        extra_frames = []
        for frame in turn_frames + [after_frame]:
            if not server_validate_frame(frame)["valid"]:
                reject("liveness_frame_invalid")
                return jsonify({"ok": False, "error": retry_turn, "retry_face": True}), 400
            try:
                extra_frames.append(_decode_image(frame))
            except Exception as error:
                reject("liveness_frame_decode_error", exception_type=type(error).__name__)
                return jsonify({"ok": False, "error": retry_turn, "retry_face": True}), 400
        try:
            with stage("liveness_challenge"):
                live = verify_liveness(challenge, data.get("liveness_nonce"), raw_frame,
                                       extra_frames[:-1], extra_frames[-1])
        except Exception as error:
            _log.error(f"[LIVENESS] challenge check unavailable: {type(error).__name__}")
            reject("liveness_challenge_unavailable", exception_type=type(error).__name__)
            return jsonify({"ok": False, "retry_face": True,
                            "error": "ระบบตรวจสอบใบหน้าขัดข้องชั่วคราว กรุณาลองใหม่อีกครั้ง"}), 503
        if not live["passed"]:
            reject("liveness_challenge_failed", failure=live["reason"], yaws=live["yaws"], rolls=live["rolls"])
            return jsonify({"ok": False, "error": retry_turn, "retry_face": True}), 400
        event("liveness_challenge", "pass", yaws=live["yaws"], rolls=live["rolls"], scores=live["scores"])
    _t8 = time.perf_counter()

    # ─── 5. Device binding (determines threshold) ─────────────────────────────
    device_id = request.headers.get("X-Device-ID", "")
    with stage("device_lookup"):
        user_res = reads["user"].result()
    user_device = ((user_res and user_res.data) or {}).get("device_id") or ""
    if user_device and device_id and user_device != device_id:
        reject("device_binding_mismatch")
        return jsonify({"ok": False, "error": "เครื่องนี้ไม่ใช่เครื่องที่ผูกกับบัญชีของคุณ — เช็คชื่อด้วยเครื่องเดิม หรือแจ้งผู้ดูแลระบบ"}), 400
    # Bind device on first check-in
    # M5: verify device_id not already bound to another student before binding
    if not user_device and device_id:
        existing = (
            supabase_admin.table("users")
            .select("id")
            .eq("device_id", device_id)
            .neq("id", student_id)
            .maybe_single()
            .execute()
        )
        if existing and existing.data:
            _log.warning(f"[DEVICE_BIND] device_id already bound to another student={existing.data.get('id')} attempt by={student_id}")
            reject("device_owned_by_other")
            return jsonify({"ok": False, "error": "อุปกรณ์นี้ถูกผูกกับบัญชีอื่นแล้ว"}), 403
        supabase_admin.table("users").update({"device_id": device_id}).eq("id", student_id).execute()

    # Device trust no longer changes the face threshold: the arcface path has one
    # threshold (ARCFACE_MATCH_THRESHOLD). The old trusted-device 0.70 FaceNet path
    # was never reachable (no device token is ever issued) and is not carried over.

    # ─── 6. Face verification (face_templates of the active model) ──────────
    score, failure = _verify_face_v2(student_id, raw_frame, reads["enrollment"],
                                     detection=face_detection.get("detection"))
    if failure is not None:
        return failure
    _perf["embed"] = round((time.perf_counter() - _t8) * 1000, 2)
    _perf["verify"] = 0.0
    _t10 = time.perf_counter()
    return _record_attendance(sess, session_id, student_id, score, antispoof_pass, liveness_action,
                              device_id, _perf, _t0, _t10, duplicate_read=reads["duplicate"])


def _verify_face_v2(student_id, raw_frame, enrollment_read=None, detection=None):
    """(best similarity, None) or (None, error response): face_templates of the active model.

    A missing enrollment of the active model_version — including a student who
    only has a legacy FaceNet512 row — is "re-enrollment required", never a
    failed match. The row's HMAC is verified before any comparison.
    """
    from app.services import face_engine, face_store
    from app.services.security_service import verify_template_integrity

    model_version = face_engine.model_version()
    with stage("biometrics_lookup"):
        enrollment = (enrollment_read.result() if enrollment_read is not None
                      else face_store.load_enrollment(supabase_admin, student_id))
    if not enrollment or enrollment.get("status") != "completed" \
            or enrollment.get("model_version") != model_version or not enrollment.get("templates"):
        reject("reenrollment_required", stored_model=(enrollment or {}).get("model_version"))
        return None, (jsonify({"ok": False, "reenroll_required": True,
                               "error": "ระบบจดจำใบหน้าได้รับการปรับปรุง — กรุณาลงทะเบียนใบหน้าใหม่ก่อนเช็คชื่อ"}), 409)
    if not verify_template_integrity(student_id, model_version, enrollment["templates"],
                                     enrollment.get("integrity_hash") or "",
                                     current_app.config["EMBEDDING_INTEGRITY_SALT"]):
        _log.warning(f"[INTEGRITY] VIOLATION (v2) student={student_id}")
        reject("embedding_integrity_failed")
        return None, (jsonify({"ok": False,
                               "error": "ข้อมูลชีวมาตรไม่สมบูรณ์ — กรุณาลงทะเบียนใบหน้าใหม่อีกครั้ง"}), 403)
    try:
        with stage("extraction"):
            live = face_engine.analyze(raw_frame, detection=detection)["embedding"]
    except Exception as error:
        _log.warning(f"[FACE] arcface analyze failed: {type(error).__name__}")
        reject("extraction_failed")
        return None, (jsonify({"ok": False, "error": "ตรวจใบหน้าไม่สำเร็จ กรุณาถ่ายใหม่อีกครั้ง",
                               "retry_face": True}), 400)
    threshold = face_engine.threshold("ARCFACE_MATCH_THRESHOLD")
    with stage("matching"):
        score = max(float(live @ t) for t in enrollment["templates"])
    _log.info(f"[FACE] engine=arcface best={score:.4f} threshold={threshold} pass={score >= threshold}")
    if score < threshold:
        reject("face_mismatch")
        return None, (jsonify({"ok": False, "error": "ใบหน้าไม่ตรงกับที่ลงทะเบียนไว้ — ถอดหน้ากาก/แว่นกันแดด หันหน้าเข้าหาแสง แล้วกด \"ลองใหม่\"", "retry_face": True}), 400)
    return score, None


def _record_attendance(sess, session_id, student_id, score, antispoof_pass, liveness_action,
                       device_id, _perf, _t0, _t10, duplicate_read=None):
    """Duplicate guard, present/late, insert. Shared by both face engines."""
    # ─── 7. Duplicate check-in guard ─────────────────────────────────────────
    # Read early (duplicate_read); the unique (session_id, student_id) constraint
    # on insert still catches a check-in that lands after that read.
    with stage("attendance_lookup"):
        dup = duplicate_read.result() if duplicate_read is not None else (
            supabase_admin.table("attendance")
            .select("id, status")
            .eq("session_id", session_id)
            .eq("student_id", student_id)
            .limit(1)
            .execute()
        )
    if dup and dup.data:
        reject("already_checked")
        prior = dup.data[0].get("status")
        prior_label = {"present": "มาเรียน", "late": "มาสาย"}.get(prior, prior)
        return jsonify({"ok": False, "already_checked": True, "status": prior,
                        "error": f"เช็คชื่อคาบนี้ไว้แล้ว ({prior_label})"}), 400

    # ─── 8. Determine attendance status (present / late) ─────────────────────
    # Inside the teacher's on-time window present, after it late (class_open.py).
    now = datetime.now(timezone.utc)
    status = class_open.checkin_status(sess, now, current_app.config)

    # ─── 9. Insert attendance record ─────────────────────────────────────────
    # ใช้ upsert + on_conflict เพื่อป้องกัน TOCTOU race condition:
    # ถ้า 2 requests เข้าพร้อมกัน ผ่าน duplicate check แล้ว insert พร้อมกัน
    # DB unique constraint บน (session_id, student_id) จะ reject request ที่ 2
    try:
        supabase_admin.table("attendance").insert({
            "session_id":      session_id,
            "student_id":      student_id,
            # Room proximity is the receipt (TOTP code or the room board's
            # signed nonce) verified above.
            "ble_pass":        False,
            # DB column keeps its name. It records the anti-spoof result; in
            # head_turn mode the turn was also verified (a failure returned
            # above), in passive mode anti-spoof is the only liveness signal.
            "liveness_pass":   antispoof_pass,
            "liveness_action": liveness_action or "",
            "face_score":      round(score, 4),
            "face_pass":       True,
            "status":          status,
            "check_in_at":     now.isoformat(),
            "device_id":       device_id or None,
        }).execute()
    except Exception as insert_err:
        err_str = str(insert_err)
        _log.warning(f"[CHECKIN] insert failed (possible duplicate): {type(insert_err).__name__}")
        # Duplicate key violation (PostgreSQL error code 23505)
        if "23505" in err_str or "duplicate" in err_str.lower() or "unique" in err_str.lower():
            reject("attendance_duplicate")
            return jsonify({"ok": False, "already_checked": True,
                            "error": "เช็คชื่อแล้ว"}), 400
        reject("attendance_insert_failed")
        return jsonify({"ok": False, "error": "บันทึกข้อมูลไม่สำเร็จ กรุณาลองใหม่"}), 500
    _perf["db"] = round((time.perf_counter() - _t10) * 1000, 2)
    _perf["total"] = round((time.perf_counter() - _t0) * 1000, 2)
    _log.info(
        "[PERF] total={total}ms validate={validate}ms session={session}ms "
        "temporal={temporal}ms "
        "fasnet={fasnet}ms onnx={onnx}ms embed={embed}ms verify={verify}ms db={db}ms".format(**_perf)
    )

    status_label = "มาเรียน" if status == "present" else "มาสาย"
    # status + check_in_at let the result screen show the recorded time (Phase 8b).
    return jsonify({"ok": True, "message": f"เช็คชื่อสำเร็จ — {status_label}",
                    "status": status, "check_in_at": now.isoformat()})


# ─── Head-turn challenge for check-in liveness ───────────────────────────────

@api_checkin_bp.route("/api/checkin/liveness/challenge", methods=["POST"])
@login_required
@role_required("student")
@_limiter.limit("10 per minute")
@csrf_protect
def checkin_liveness_challenge():
    """Issue the single random gesture (turn or tilt) the next /api/checkin must show."""
    challenge = new_liveness_challenge(count=CHECKIN_ACTIONS)
    session["checkin_liveness_challenge"] = challenge
    return jsonify({"nonce": challenge["nonce"], "actions": challenge["actions"],
                    "expires_in": LIVENESS_CHALLENGE_TTL_S})


def _via_code(data):
    """The student proved the room with the code on the teacher's screen (CHECKIN_SESSION_CODE)."""
    return data.get("proximity_via") == "code" and bool(current_app.config.get("CHECKIN_SESSION_CODE"))


def _eligible(data):
    student_id = session["user_id"]
    session_id = data.get("session_id")
    proximity_method = current_app.config.get("CHECKIN_PROXIMITY_METHOD", "ble")
    # The student's courses are read while the session is looked up, instead of one
    # query after the other (~125 ms each, on every proximity check and check-in;
    # measured 2026-11-10). The answer is only used at "enrollment_lookup" below.
    client = supabase_admin
    courses_read = _read_pool.submit(lambda: (
        client.table("course_enrollments").select("course_id")
        .eq("student_id", student_id).execute()))
    # ─── 1. Verify session is still open ─────────────────────────────────────
    with stage("session_lookup"):
        sess_res = (
            supabase_admin.table("sessions")
            # opened_at/present_minutes after migration 20261103. The room key comes
            # with the session, so _ble_secret needs no query of its own (~125 ms).
            .select("*, beacons(ble_room_code, ble_secret)")
            .eq("id", session_id)
            .maybe_single()
            .execute()
        )
    if not sess_res or not sess_res.data:
        reject("session_missing")
        return None, (jsonify({"ok": False, "error": "ไม่พบคาบเรียนนี้"}), 404)
    sess = sess_res.data
    joined_beacon = sess.get("beacons")
    if isinstance(joined_beacon, dict) and "ble_secret" in joined_beacon and sess.get("beacon_id"):
        # Taken out of the session row at once: the row travels on, the key does not.
        g.ble_secrets = {sess["beacon_id"]: joined_beacon.pop("ble_secret")}
    if not sess.get("is_open"):
        reject("session_closed")
        return None, (jsonify({"ok": False, "error": "คาบเรียนนี้ปิดการเช็คชื่อแล้ว"}), 400)

    # ─── 1c. BLE room proximity check (replaces TOTP when enabled) ───────────
    # Skipped for the teacher's session code: that code is bound to this session,
    # and /api/checkin accepts it only through a receipt issued for method "code".
    if proximity_method in ("ble", "broadcast") and not _via_code(data):
        beacon = sess.get("beacons") or {}
        configured_room = (beacon.get("ble_room_code") or "").strip()
        if not configured_room:
            _log.error(f"[BLE_ROOM] beacon not configured for session={session_id}")
            reject("ble_beacon_unconfigured")
            return None, (jsonify({"ok": False, "error_code": "room_code_unavailable",
                            "error": "ระบบตรวจสอบตำแหน่งห้องเรียนขัดข้องชั่วคราว กรุณาแจ้งอาจารย์",
                            "retry_room_code": True}), 503)
        submitted_room = data.get("room_code")
        submitted_room = submitted_room.strip() if isinstance(submitted_room, str) else ""
        if not submitted_room:
            reject("ble_room_code_missing")
            return None, (jsonify({"ok": False, "error_code": "room_code_invalid",
                            "error": "กรุณากดหาอุปกรณ์ในห้องเรียนก่อนเช็คชื่อ",
                            "retry_room_code": True}), 400)
        if submitted_room != configured_room:
            _log.warning(f"[BLE_ROOM] mismatch student={student_id} session={session_id}")
            reject("ble_room_mismatch")
            return None, (jsonify({"ok": False, "error_code": "room_code_invalid",
                            "error": "อุปกรณ์ที่เชื่อมต่อไม่ใช่ของห้องเรียนนี้ กรุณาลองใหม่ในห้องที่ถูกต้อง",
                            "retry_room_code": True}), 400)
        event("ble_room", "pass")

    # A session id is not authorization. The student must belong to the course.
    with stage("enrollment_lookup"):
        enrollment = courses_read.result()
    enrolled_courses = {row["course_id"] for row in ((enrollment.data if enrollment else None) or [])}
    if not sess.get("course_id") or sess["course_id"] not in enrolled_courses:
        _log.warning(
            f"[CHECKIN] student={student_id} attempted session={session_id} "
            "without course enrollment"
        )
        reject("course_not_enrolled")
        return None, (jsonify({"ok": False, "error": "คุณไม่ได้ลงทะเบียนในรายวิชานี้"}), 403)

    # ─── Check-in window (checkin_duration minutes from start) ───────────────
    checkin_duration = sess.get("checkin_duration")
    if checkin_duration and sess.get("start_time"):
        from datetime import timedelta
        open_at  = dtparser.parse(sess["start_time"])
        deadline = open_at + timedelta(minutes=int(checkin_duration))
        if datetime.now(timezone.utc) > deadline:
            reject("checkin_deadline_exceeded")
            return None, (jsonify({"ok": False, "error": f"หมดเวลาเช็คชื่อแล้ว (รับ {checkin_duration} นาที)"}), 400)
    return sess, None


def _receipt_message(reason):
    if reason == "proximity_receipt_expired":
        return "ผลยืนยันตำแหน่งห้องเรียนหมดอายุ กรุณายืนยันใหม่ก่อนเช็คชื่อ"
    if reason == "proximity_verifier_error":
        return "ระบบตรวจสอบตำแหน่งห้องเรียนขัดข้องชั่วคราว กรุณาลองใหม่อีกครั้ง"
    return "กรุณายืนยันตำแหน่งห้องเรียนใหม่ก่อนเช็คชื่อ"


def _receipt_method(data):
    """(method, max_age): LINE or teacher-code receipts when enabled, else the configured method."""
    if data.get("proximity_via") == "line" and current_app.config.get("LINE_BEACON_ENABLED"):
        from app.services.line_beacon import RECEIPT_TTL_SECONDS
        return "line", RECEIPT_TTL_SECONDS
    if _via_code(data):
        return "code", proximity_receipt.TTL_SECONDS
    return current_app.config.get("CHECKIN_PROXIMITY_METHOD", "ble"), proximity_receipt.TTL_SECONDS


def _verify_receipt(data):
    try:
        method, max_age = _receipt_method(data)
        reason = proximity_receipt.verify(data.get("proximity_receipt"),
            current_app.config["PROXIMITY_RECEIPT_SECRET"], session["user_id"],
            data.get("session_id"), method, data.get("room_code"), max_age=max_age)
    except Exception:
        reason = "proximity_verifier_error"
    if reason:
        reject(reason)
        return jsonify(ok=False, error_code=reason, retry_room_code=True,
                       error=_receipt_message(reason)), 503 if reason == "proximity_verifier_error" else 400
    event("proximity_receipt", "pass")


@api_checkin_bp.route("/api/checkin/proximity", methods=["POST"])
@audited_checkin
@login_required
@role_required("student")
@_limiter.limit("5 per minute")
@csrf_protect
def checkin_proximity():
    data = request.get_json()
    if not isinstance(data, dict) or not data:
        reject("payload_empty")
        return jsonify(ok=False, error="ไม่พบข้อมูล"), 400
    proximity_method = current_app.config.get("CHECKIN_PROXIMITY_METHOD", "ble")
    via_code = _via_code(data)
    # Room possession factor. TOTP: cheap, checked before any DB/costly work,
    # exactly as before. BLE: needs the session's beacon, so the room code is
    # compared in _eligible (§1c) and the board's signed nonce right after it.
    # Teacher's session code: checked after _eligible, against this session.
    if proximity_method == "totp" and not via_code:
        # Configuration is validated at boot; unexpected verifier failures are F-16 503.
        try:
            room_code_valid = verify_code(data.get("room_code"), current_app.config["ESP32_TOTP_SECRET"])
        except Exception:
            event("totp", "verifier_error")
            _log.error("[ROOM_CODE] verifier system failure")
            reject("totp_verifier_error")
            return jsonify({"ok": False, "error_code": "room_code_unavailable",
                            "error": "ระบบตรวจสอบรหัสห้องขัดข้องชั่วคราว กรุณาลองใหม่อีกครั้ง หรือแจ้งอาจารย์หากยังพบปัญหา",
                            "retry_room_code": True}), 503
        event("totp", "pass" if room_code_valid else "wrong_or_stale")
        if not room_code_valid:
            message = ("กรุณากรอกรหัสห้อง 6 หลักจากจอในห้องเรียน" if not data.get("room_code") else
                       "รหัสห้องไม่ถูกต้องหรือหมดอายุ กรุณาดูรหัสปัจจุบันจากจอในห้องเรียนแล้วกรอกใหม่")
            reject("totp_invalid")
            return jsonify({"ok": False, "error_code": "room_code_invalid",
                            "error": message, "retry_room_code": True}), 400

    try:
        sess, error = _eligible(data)
        if error is not None:
            return error
        method, room = proximity_method, data.get("room_code")
        if via_code:
            from app.services import session_code
            code = data.get("session_code")
            ok = session_code.verify(current_app.config["PROXIMITY_RECEIPT_SECRET"], data.get("session_id"),
                                     code.strip() if isinstance(code, str) else code)
            event("session_code", "pass" if ok else "wrong_or_stale")
            if not ok:
                reject("session_code_invalid")
                return jsonify(ok=False, error_code="room_code_invalid", retry_room_code=True,
                               error="รหัสไม่ถูกต้องหรือหมดอายุ — ดูรหัสล่าสุดจากจอของอาจารย์แล้วกรอกใหม่"), 400
            method, room = "code", ""
        elif proximity_method == "ble":
            ble_error = _verify_ble_response(sess, data)
            if ble_error is not None:
                return ble_error
        elif proximity_method == "broadcast":
            broadcast_error = _verify_broadcast(sess, data)
            if broadcast_error is not None:
                return broadcast_error
        token = proximity_receipt.issue(current_app.config["PROXIMITY_RECEIPT_SECRET"],
            session["user_id"], data.get("session_id"), method, room)
    except Exception as error:
        reject("proximity_verifier_error", exception_type=type(error).__name__)
        return jsonify(ok=False, error=_receipt_message("proximity_verifier_error")), 503
    event("proximity_preflight", "pass")
    response = jsonify(ok=True, proximity_receipt=token, expires_in=proximity_receipt.TTL_SECONDS)
    response.headers["Cache-Control"] = "no-store"
    return response


# ─── BLE challenge: the room board signs a server nonce ──────────────────────

@api_checkin_bp.route("/api/checkin/ble/challenge", methods=["POST"])
@audited_checkin
@login_required
@role_required("student")
@_limiter.limit("10 per minute")
@csrf_protect
def checkin_ble_challenge():
    """Issue the nonce the room board must sign (BLE mode). One pending per student."""
    if current_app.config.get("CHECKIN_PROXIMITY_METHOD", "ble") != "ble":
        reject("ble_challenge_disabled")
        return jsonify(ok=False, error="ไม่ได้เปิดใช้การยืนยันด้วย Bluetooth"), 404
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        reject("payload_empty")
        return jsonify(ok=False, error="ไม่พบข้อมูล"), 400
    try:
        sess, error = _eligible(data)          # session open, enrolled, right room code
        if error is not None:
            return error
        if not _ble_secret(sess.get("beacon_id")):
            return _ble_unconfigured()
    except Exception as error:
        reject("proximity_verifier_error", exception_type=type(error).__name__)
        return jsonify(ok=False, error=_receipt_message("proximity_verifier_error")), 503
    challenge = ble_challenge.new_challenge(data.get("session_id"), sess.get("beacon_id"))
    session["ble_challenge"] = challenge
    event("ble_challenge", "issued")
    response = jsonify(ok=True, nonce=challenge["nonce"], expires_in=ble_challenge.TTL_SECONDS)
    response.headers["Cache-Control"] = "no-store"
    return response


def _ble_secret(beacon_id):
    """The room key stays in this function's caller: never logged or returned."""
    if not beacon_id:
        return None
    known = getattr(g, "ble_secrets", None) or {}
    if beacon_id in known:          # read with the session in _eligible
        return known[beacon_id]
    res = (supabase_admin.table("beacons").select("ble_secret")
           .eq("id", beacon_id).maybe_single().execute())
    return ((res.data if res else None) or {}).get("ble_secret")


def _ble_unconfigured():
    reject("ble_secret_unconfigured")
    return jsonify(ok=False, error_code="room_code_unavailable", retry_room_code=True,
                   error="อุปกรณ์ของห้องนี้ยังไม่ได้ตั้งค่า กรุณาแจ้งอาจารย์"), 503


def _verify_ble_response(sess, data):
    challenge = session.pop("ble_challenge", None)   # one answer per nonce
    # Two requests on one cookie can both pop it before either saves the session.
    if challenge and not single_use.claim("ble", challenge.get("nonce"), ble_challenge.TTL_SECONDS + 5):
        reject("ble_challenge_reused")
        return jsonify(ok=False, error_code="room_code_invalid", retry_room_code=True,
                       error="หมดเวลายืนยันกับอุปกรณ์ในห้อง กรุณากดหาอุปกรณ์ใหม่"), 400
    secret = _ble_secret(sess.get("beacon_id"))
    if not secret:
        return _ble_unconfigured()
    reason = ble_challenge.verify(challenge, data.get("session_id"), sess.get("beacon_id"),
                                  secret, data.get("ble_response"))
    if reason:
        reject(reason)
        message = ("หมดเวลายืนยันกับอุปกรณ์ในห้อง กรุณากดหาอุปกรณ์ใหม่"
                   if reason == "ble_challenge_expired" else
                   "อุปกรณ์ในห้องยืนยันไม่ผ่าน กรุณากดหาอุปกรณ์ใหม่ หากยังไม่ได้ให้แจ้งอาจารย์")
        return jsonify(ok=False, error_code="room_code_invalid", retry_room_code=True,
                       error=message), 400
    event("ble_challenge", "pass")
    return None


def _verify_broadcast(sess, data):
    """The app read the room board's signed rolling code (firmware/smartcheck_broadcast)."""
    from app.services import broadcast_beacon
    secret = _ble_secret(sess.get("beacon_id"))
    if not secret:
        return _ble_unconfigured()
    counter = broadcast_beacon.verify(secret, data.get("room_code"), data.get("broadcast_payload"))
    if counter is None:
        reason = "broadcast_invalid"
    elif not broadcast_beacon.fresh(supabase_admin, sess.get("beacon_id"), counter):
        reason = "broadcast_stale"
    else:
        event("broadcast", "pass")
        return None
    reject(reason)
    return jsonify(ok=False, error_code="room_code_invalid", retry_room_code=True,
                   error="รหัสจากอุปกรณ์ในห้องไม่ถูกต้องหรือหมดอายุ กรุณาสแกนใหม่ในห้องเรียน"), 400
