import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from datetime import datetime, timezone
from dateutil import parser as dtparser
from flask import Blueprint, request, jsonify, session, current_app, g, after_this_request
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
from app.services import class_open, proximity_receipt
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

_REQUEST_ID = re.compile(r"[A-Za-z0-9-]{8,40}")


def _client_rid():
    """The phone's own id for this attempt (X-Client-Request-ID), or None.

    Joins the [REQ]/[CLIENT] lines to the phone's [CLIENT_RESULT] line. The server's
    request_id (request_audit) stays the id of every log line and of X-Request-ID.
    """
    rid = request.headers.get("X-Client-Request-ID", "")
    return rid if _REQUEST_ID.fullmatch(rid) else None


def _b64_bytes(value):
    """Decoded size in bytes of a (data URL) base64 string, without decoding it."""
    if not isinstance(value, str):
        return None
    b64 = value.split(",", 1)[-1]
    return len(b64) * 3 // 4 - b64[-2:].count("=")


def _start_timing_log(t0, perf):
    """One [REQ] line per /api/checkin response, whatever path it took (speed report).

    Sizes, the wait for a face-model slot, and compute time per model. Never logs
    the image, the board code, the receipt or any token.
    """
    from app.services import face_engine
    g.checkin_client_rid = _client_rid()
    face_engine.take_wait_ms()      # this request's tallies start at zero
    face_engine.take_model_ms()

    @after_this_request
    def _log_timing(response):
        total = (time.perf_counter() - t0) * 1000
        models = face_engine.take_model_ms()
        # The body the route parsed (nothing when it was refused before parsing).
        data = getattr(g, "checkin_body", None)
        data = data if isinstance(data, dict) else {}
        burst = data.get("face_images")
        burst = burst if isinstance(burst, list) else []
        _log.info(
            "[REQ] client_rid=%s status=%s total=%.0fms wait=%.0fms scrfd=%.0fms fasnet=%.0fms onnx=%.0fms "
            "3d68=%.0fms arcface=%.0fms session=%sms db_write=%sms req_bytes=%s jpeg_bytes=%s "
            "burst=%d burst_bytes=%s",
            g.checkin_client_rid, response.status_code, total, face_engine.take_wait_ms(),
            *(models.get(k, 0.0) for k in ("scrfd", "fasnet", "onnx", "3d68", "arcface")),
            perf.get("session"), perf.get("db"), request.content_length,
            _b64_bytes(data.get("face_image")), len(burst),
            sum(_b64_bytes(b) or 0 for b in burst),
        )
        # The phone subtracts this from its own round trip: upload + network time,
        # without comparing the two clocks.
        response.headers.add("Server-Timing", f"checkin;dur={total:.1f}")
        return response


@api_checkin_bp.route("/api/checkin", methods=["POST"])
@audited_checkin
@login_required
@role_required("student")
# 10, not 5 (2026-12-03): a weak-signal answer makes the page send once more by itself
# (Phase 27b), so one tap can be two requests; three taps hit 5 in the live test.
@_limiter.limit("10 per minute")
@csrf_protect
def checkin():
    # TEMP PERF: instrumentation for docs/review/06-performance.md — remove after measurement
    _t0 = time.perf_counter()
    _perf = {}
    _start_timing_log(_t0, _perf)
    student_id = session["user_id"]
    data = request.get_json()
    g.checkin_body = data

    if not isinstance(data, dict) or not data:
        reject("payload_empty")
        return jsonify({"ok": False, "error": "ไม่พบข้อมูล"}), 400

    session_id      = data.get("session_id")
    liveness_action = data.get("liveness_action", "") or ""
    face_image      = data.get("face_image")

    # Phone-side step times for the speed report: logged only, never trusted for a decision.
    # lag: longest the page was busy during the board scan; results: scan results that reached
    # the page; unfiltered: 1 if the scan had to drop the Android filter (broadcast_room_scanner.js).
    _CLIENT_TIMING_KEYS = ("page_ms", "scan_ms", "first_ms", "capture_ms", "camera_ms", "face_ms", "frames", "resets",
                          "prescan_ms", "lag_ms", "results", "unfiltered")
    timing = data.get("client_timing")
    if isinstance(timing, dict):
        clean = {k: int(timing[k]) for k in _CLIENT_TIMING_KEYS
                 if isinstance(timing.get(k), (int, float)) and not isinstance(timing.get(k), bool)
                 and 0 <= timing[k] < 600_000}
        _log.info("[CLIENT] client_rid=%s page=%sms scan=%sms first=%sms capture=%sms camera=%sms face=%sms frames=%s "
                  "resets=%s prescan=%sms lag=%sms results=%s unfiltered=%s",
                  g.checkin_client_rid, *(clean.get(k) for k in _CLIENT_TIMING_KEYS))

    receipt_error = _verify_receipt(data)
    if receipt_error is not None:
        return receipt_error
    # Which board of the room this check-in used (6601A / 6601B), shown to the teacher
    # (2026-12-02). The receipt is bound to room_code, so it is the board the server checked.
    g.checkin_board = _receipt_board(data)
    # Signal strength the phone heard (Phase 26a): recorded only, see _client_rssi.
    g.checkin_rssi, g.checkin_rssi_detail = _client_rssi(data) if g.checkin_board else (None, None)
    if g.checkin_rssi is not None:
        _log.info("[RSSI] client_rid=%s board=%s strongest=%s detail=%s", g.checkin_client_rid,
                  g.checkin_board, g.checkin_rssi, json.dumps(g.checkin_rssi_detail, separators=(",", ":")))

    # M7: whitelist liveness_action — reject arbitrary strings. Check-in liveness is
    # passive: the anti-spoof models on the face frame (no gesture).
    _ALLOWED_LIVENESS_ACTIONS = {"passive"}
    if not isinstance(liveness_action, str) or liveness_action not in _ALLOWED_LIVENESS_ACTIONS:
        reject("liveness_action_invalid", received=data.get("liveness_action"))
        return jsonify({"ok": False, "error": "ข้อมูลไม่ถูกต้อง"}), 400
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
    # Phase 27b: signal too weak for the room → rejected before any face work.
    rssi_error = _rssi_gate(sess)
    if rssi_error is not None:
        return rssi_error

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
            # Embedding only: no head pose at check-in (3D-68 skipped).
            face = face_engine.analyze(raw_frame, detection=detection, pose=False)
            live = face["embedding"]
    except Exception as error:
        _log.warning(f"[FACE] arcface analyze failed: {type(error).__name__}")
        reject("extraction_failed")
        return None, (jsonify({"ok": False, "error": "ตรวจใบหน้าไม่สำเร็จ กรุณาถ่ายใหม่อีกครั้ง",
                               "retry_face": True}), 400)
    # Half a face (only the eyes) still matches, so the whole face must be in the photo.
    cut = face_engine.face_cut_off(face["bbox"], raw_frame.shape) if face.get("bbox") else None
    if cut:
        _log.info(f"[FACE] face cut off at the {cut} of the photo")
        reject("face_cut_off", side=cut)
        return None, (jsonify({"ok": False, "error": "เห็นใบหน้าไม่ครบ — ถอยออกจากกล้องเล็กน้อยให้เห็นทั้งหน้า ตั้งแต่หน้าผากถึงคาง แล้วกด \"ลองใหม่\"",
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
    if dup and dup.data and current_app.config.get("CHECKIN_TEST_REPEAT"):
        # Test mode (Phase 32): replace this student's earlier check-in of this class;
        # every attempt stays in the logs.
        supabase_admin.table("attendance").delete().eq("id", dup.data[0]["id"]).execute()
        _log.info("[TEST_REPEAT] replaced earlier check-in session=%s student=%s", session_id, student_id)
        dup = None
    if dup and dup.data:
        reject("already_checked")
        prior = dup.data[0].get("status")
        prior_label = {"present": "มาเรียน", "late": "มาสาย", "manual": "อาจารย์เช็คชื่อให้",
                       "absent": "อาจารย์บันทึกว่าขาด", "excused": "ลา"}.get(prior, prior)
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
    row = {
        "session_id":      session_id,
        "student_id":      student_id,
        # Room proximity is the receipt (TOTP code or the room board's
        # signed rolling code) verified above.
        "ble_pass":        False,
        # DB column keeps its name. It records the anti-spoof result, the
        # only liveness signal at check-in (passive, no gesture).
        "liveness_pass":   antispoof_pass,
        "liveness_action": liveness_action or "",
        "face_score":      round(score, 4),
        "face_pass":       True,
        "status":          status,
        "check_in_at":     now.isoformat(),
        "device_id":       device_id or None,
        # Migration 20261202e. None for code / LINE receipts.
        "board_code":      getattr(g, "checkin_board", None),
    }
    # Migration 20261203_attendance_ble_rssi (Phase 26a). Recorded only.
    if getattr(g, "checkin_rssi", None) is not None:
        row["ble_rssi"] = g.checkin_rssi
        row["ble_rssi_detail"] = g.checkin_rssi_detail
    try:
        try:
            supabase_admin.table("attendance").insert(row).execute()
        except Exception as rssi_err:
            # The RSSI columns are not there yet (migration not applied): the check-in
            # still records, without them.
            if "ble_rssi" not in row or "ble_rssi" not in str(rssi_err):
                raise
            _log.warning("[CHECKIN] attendance.ble_rssi missing — apply migration 20261203_attendance_ble_rssi")
            row.pop("ble_rssi")
            row.pop("ble_rssi_detail")
            supabase_admin.table("attendance").insert(row).execute()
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


def _via_code(data):
    """The student proved the room with the code on the teacher's screen (CHECKIN_SESSION_CODE)."""
    return data.get("proximity_via") == "code" and bool(current_app.config.get("CHECKIN_SESSION_CODE"))


def _eligible(data):
    student_id = session["user_id"]
    session_id = data.get("session_id")
    proximity_method = current_app.config.get("CHECKIN_PROXIMITY_METHOD", "broadcast")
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
            # rssi_min: the room's signal cut-off (Phase 27b, migration 20261203b).
            .select("*, beacons(room_name, ble_room_code, ble_secret, rssi_min)")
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

    # ─── 1c. Room board (broadcast) proximity check (replaces TOTP when enabled) ─
    # Skipped for the teacher's session code: that code is bound to this session,
    # and /api/checkin accepts it only through a receipt issued for method "code".
    if proximity_method == "broadcast" and not _via_code(data):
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
        # Another board of the same room (6601B for a class on 6601A): its own key.
        other = None
        if submitted_room != configured_room:
            from app.services import room_boards
            other = room_boards.sibling(supabase_admin, beacon, submitted_room)
            if other:
                g.board_id = other["id"]
                g.ble_secrets = {**(getattr(g, "ble_secrets", None) or {}), other["id"]: other.get("ble_secret")}
        if submitted_room != configured_room and not other:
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


_BOARD_CODE = re.compile(r"^[A-Za-z0-9_-]{1,8}$")


def _receipt_board(data):
    """The board code of a broadcast receipt, or None (teacher code, LINE, other methods)."""
    method, _ = _receipt_method(data)
    code = data.get("room_code")
    if method != "broadcast" or not isinstance(code, str) or not _BOARD_CODE.match(code):
        return None
    return code


_RSSI_MIN, _RSSI_MAX = -127, -1


def _rssi_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and _RSSI_MIN <= value <= _RSSI_MAX)


def _client_rssi(data):
    """(strongest board median in dBm, detail) from the phone's report, or (None, None).

    Phase 26a (2026-12-03): stored for the teacher's class page and for choosing a
    cut-off later. Never part of a decision: the phone measures it, so a modified app
    could send any number. Detail: {"window_ms": int|None, "boards": {code: {n, median, max}}}.
    """
    raw = data.get("ble_rssi")
    if not isinstance(raw, dict) or not isinstance(raw.get("boards"), dict):
        return None, None
    boards = {}
    for code, b in list(raw["boards"].items())[:4]:
        if not isinstance(code, str) or not _BOARD_CODE.match(code) or not isinstance(b, dict):
            continue
        n, median, peak = b.get("n"), b.get("median"), b.get("max")
        if not (isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= 1000
                and _rssi_number(median) and _rssi_number(peak)):
            continue
        boards[code] = {"n": n, "median": round(float(median), 1), "max": round(peak)}
    if not boards:
        return None, None
    window = raw.get("window_ms")
    window = int(window) if (isinstance(window, (int, float)) and not isinstance(window, bool)
                             and 0 <= window < 600_000) else None
    return round(max(b["median"] for b in boards.values())), {"window_ms": window, "boards": boards}


# Phase 28a (2026-12-04): three states instead of one cut. The 12-03/04 tests showed a
# student standing in an open doorway hearing the boards as strongly as the weakest seats,
# so a reading just under the room's cut is "uncertain" (move further in and retry), and
# only a reading well under it is "outside". The band has no column of its own (no
# migration): it is this many dB under beacons.rssi_min for every room.
RSSI_UNCERTAIN_DB = 6
# Fewer adverts than this in the whole window (all boards together) is too few to judge:
# the check-in page sometimes hears only 1-2 per 5 s (cause not found yet).
RSSI_MIN_SAMPLES = 4


def _room_cuts(sess):
    """{board code: cut} of the room's boards that are measured (Phase 29, 2026-12-04).

    A room can measure one board only: on 12-04 board 6601B's signal reached the corridor
    as strongly as the weakest seats, while 6601A (back wall, 4.39 m from the corridor)
    stayed 7 dB apart. A board with no rssi_min in a room where another board has one is
    not measured. {} = the room has no cut-off (check off). If the room cannot be read,
    the class's own board's cut applies to every board ("*"), as before Phase 29.
    """
    beacon = sess.get("beacons") or {}
    room, own_cut = beacon.get("room_name"), beacon.get("rssi_min")
    if room:
        try:
            rows = (supabase_admin.table("beacons").select("ble_room_code, rssi_min")
                    .eq("room_name", room).eq("is_active", True).execute().data or [])
            return {r["ble_room_code"]: r["rssi_min"] for r in rows
                    if r.get("ble_room_code") and r.get("rssi_min") is not None}
        except Exception as error:
            _log.warning("[RSSI_GATE] room boards unreadable (%s): class board's cut for all",
                         type(error).__name__)
    return {"*": own_cut} if own_cut is not None else {}


def _rssi_state(detail, cuts):
    """(state, board, median, cut) of a signal report against the room's measured boards.

    state: 'inside', 'uncertain', 'outside' or 'few'. Only boards in `cuts` count
    ("*" = every board); the one furthest above its own cut decides.
    """
    boards = (detail or {}).get("boards") or {}
    judged = [(code, b, cuts.get(code, cuts.get("*"))) for code, b in boards.items()]
    judged = [(code, b, cut) for code, b, cut in judged if cut is not None]
    if not judged:
        return "uncertain", None, None, None   # no report, or no measured board heard
    if sum(b.get("n", 0) for _, b, _ in judged) < RSSI_MIN_SAMPLES:
        code, b, cut = judged[0]
        return "few", code, b.get("median"), cut
    code, b, cut = max(judged, key=lambda j: j[1]["median"] - j[2])
    median = b["median"]
    if median >= cut:
        return "inside", code, median, cut
    if median < cut - RSSI_UNCERTAIN_DB:
        return "outside", code, median, cut
    return "uncertain", code, median, cut


def _rssi_gate(sess):
    """Judge a board check-in by the room's signal cut-off (Phase 27b, three states 28a,
    measured boards only 29).

    Off when no board of the room has rssi_min, and for teacher-code / LINE check-ins
    (no board). inside: go on to the face check. uncertain / few / no report / measured
    board not heard: 400 rssi_weak with retry_rssi (the page listens again by itself
    once, then asks the student to move further into the room). outside: 400
    rssi_outside without retry_rssi.
    No lock-out after repeated tries: the 12-03 test showed a student at the door
    (O2) passing within three tries anyway, while a student who tried from the corridor
    and then sat down was locked out. The check-in rate limit still applies.
    The phone measures the signal, so a modified app can still send any number: this
    keeps an honest app out of the corridor, it does not stop a relay or a modified app.
    """
    if not getattr(g, "checkin_board", None):
        return None
    cuts = _room_cuts(sess)
    if not cuts:
        return None
    detail = getattr(g, "checkin_rssi_detail", None)
    state, board, rssi, cut = _rssi_state(detail, cuts)
    _log.info("[RSSI_GATE] client_rid=%s state=%s board=%s rssi=%s cut=%s outside_below=%s cuts=%s",
              getattr(g, "checkin_client_rid", None), state, board, rssi, cut,
              None if cut is None else cut - RSSI_UNCERTAIN_DB, cuts)
    if state == "inside":
        event("ble_rssi", "pass", rssi=rssi, cut=cut, board=board)
        return None
    if state == "outside":
        reject("rssi_outside", rssi=rssi, cut=cut, board=board)
        return jsonify(ok=False, error_code="rssi_outside", rssi_state=state, retry_room_code=True,
                       error='สัญญาณจากบอร์ดอ่อนมาก — ดูเหมือนคุณอยู่นอกห้องเรียน '
                             'เข้าไปในห้องแล้วกด "ลองใหม่"'), 400
    reject("rssi_weak", rssi=rssi, cut=cut, state=state, board=board)
    return jsonify(ok=False, error_code="rssi_weak", rssi_state=state, retry_rssi=True, retry_room_code=True,
                   error='สัญญาณจากบอร์ดห้องเรียนยังไม่ชัด — เดินเข้ามาในห้องอีกนิด '
                         'ห่างจากประตู แล้วกด "ลองใหม่"'), 400


def _receipt_method(data):
    """(method, max_age): LINE or teacher-code receipts when enabled, else the configured method."""
    if data.get("proximity_via") == "line" and current_app.config.get("LINE_BEACON_ENABLED"):
        from app.services.line_beacon import RECEIPT_TTL_SECONDS
        return "line", RECEIPT_TTL_SECONDS
    if _via_code(data):
        return "code", proximity_receipt.TTL_SECONDS
    return current_app.config.get("CHECKIN_PROXIMITY_METHOD", "broadcast"), proximity_receipt.TTL_SECONDS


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


# Phone-side marks, in ms since the check-in page started loading (performance.now()),
# sent after the check-in answer so the upload and the result can be included.
# Logged only (one [CLIENT_RESULT] line), never used for a decision.
# ble_scan_asked/ble_board_heard: scan asked for / this room's board heard (the rest of
# the scan is plugin calls). mesh_*: face model script, initialize(), first (blank) frame;
# *_block/_longest are durations: main-thread time taken by long tasks in that step.
_RESULT_MARKS = ("screen_ready", "ble_scan_start", "ble_scan_asked", "ble_board_heard", "ble_token_found",
                 "mesh_script_start", "mesh_script_ready", "mesh_init_start", "mesh_init_done",
                 "mesh_warm_done", "camera_ready", "video_playing", "first_frame", "first_face",
                 "capture_complete", "upload_start", "response_start", "attendance_result",
                 "round_trip", "server", "upload_est", "body_bytes",
                 "mesh_init_block", "mesh_init_longest", "mesh_warm_block")
_RESULT_OUTCOMES = {"success", "already", "spoof", "error", "unknown"}


@api_checkin_bp.route("/api/checkin/timing", methods=["POST"])
@login_required
@role_required("student")
@_limiter.limit("20 per minute")
@csrf_protect
def checkin_timing():
    data = request.get_json(silent=True)
    data = data if isinstance(data, dict) else {}
    rid = data.get("rid")
    rid = rid if isinstance(rid, str) and _REQUEST_ID.fullmatch(rid) else None
    outcome = data.get("outcome") if data.get("outcome") in _RESULT_OUTCOMES else None
    marks = data.get("marks") if isinstance(data.get("marks"), dict) else {}
    clean = {k: int(marks[k]) for k in _RESULT_MARKS
             if isinstance(marks.get(k), (int, float)) and not isinstance(marks.get(k), bool)
             and 0 <= marks[k] < 100_000_000}
    result = clean.get("attendance_result")
    # cold: tap that opened the page -> result; ready: page ready -> result.
    cold = result
    ready = result - clean["screen_ready"] if result is not None and "screen_ready" in clean else None
    _log.info("[CLIENT_RESULT] client_rid=%s outcome=%s cold=%sms ready=%sms " + " ".join(f"{k}=%s" for k in _RESULT_MARKS),
              rid, outcome, cold, ready, *(clean.get(k) for k in _RESULT_MARKS))
    return "", 204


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
    proximity_method = current_app.config.get("CHECKIN_PROXIMITY_METHOD", "broadcast")
    via_code = _via_code(data)
    # Room possession factor. TOTP: cheap, checked before any DB/costly work,
    # exactly as before. Broadcast: needs the session's beacon, so the room code is
    # compared in _eligible (§1c) and the board's signed rolling code right after it.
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


def _verify_broadcast(sess, data):
    """The app read the room board's signed rolling code (firmware/smartcheck_broadcast)."""
    from app.services import broadcast_beacon
    board_id = getattr(g, "board_id", None) or sess.get("beacon_id")   # the board heard
    secret = _ble_secret(board_id)
    if not secret:
        return _ble_unconfigured()
    counter = broadcast_beacon.verify(secret, data.get("room_code"), data.get("broadcast_payload"))
    # Which board of the room the phone heard (6601A / 6601B), for the log (2026-12-01).
    # The code comes from the phone, so only a plain board code is written.
    code = data.get("room_code")
    board = code if isinstance(code, str) and re.fullmatch(r"[!-~]{1,8}", code) else "[invalid]"
    if counter is None:
        reason = "broadcast_invalid"
    elif not broadcast_beacon.fresh(supabase_admin, board_id, counter):
        reason = "broadcast_stale"
    else:
        event("broadcast", "pass", board=board)
        return None
    reject(reason, board=board)
    return jsonify(ok=False, error_code="room_code_invalid", retry_room_code=True,
                   error="รหัสจากอุปกรณ์ในห้องไม่ถูกต้องหรือหมดอายุ กรุณาสแกนใหม่ในห้องเรียน"), 400
