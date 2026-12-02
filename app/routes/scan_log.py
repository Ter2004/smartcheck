"""The student app reports each search for the room board here (Phase 23, 2026-12-02)."""
from flask import Blueprint, request, session

from app import limiter, supabase_admin
from app.routes.auth import login_required, role_required
from app.services import scan_log
from app.services.security_service import csrf_protect

scan_log_bp = Blueprint("scan_log", __name__)


@scan_log_bp.route("/api/scan-log", methods=["POST"])
@login_required
@role_required("student")
@limiter.limit("30 per minute")
@csrf_protect
def report():
    row = scan_log.clean(request.get_json(silent=True))
    if row is None:
        return "", 400
    scan_log.record(supabase_admin, session["user_id"], row)
    return "", 204          # logging only: the app never waits on or shows this
