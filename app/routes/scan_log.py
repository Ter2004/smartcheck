"""The student app reports each search for the room board here (Phase 23, 2026-12-02)."""
import logging
import re

from flask import Blueprint, request, session

from app import limiter, supabase_admin
from app.routes.auth import login_required, role_required
from app.services import scan_log
from app.services.security_service import csrf_protect

scan_log_bp = Blueprint("scan_log", __name__)
_log = logging.getLogger("smartcheck.scan_log")
# The phone model in an Android User-Agent ("Android 13; CPH2339 Build/..."); some phones
# hide it ("K"), so the test sheet still notes the model by hand.
_MODEL = re.compile(r"Android [\d.]+; ([^;)]{1,40})")


def phone_model(user_agent):
    m = _MODEL.search(user_agent or "")
    return m.group(1).split(" Build/")[0].strip() if m else None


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
    # Also in the server log, with the phone model, for the test analysis (Phase 32).
    _log.info("[SCAN_LOG] user=%s source=%s result=%s ms=%s detail=%s model=%s", session["user_id"],
              row["source"], row["result"], row["ms"], row["detail"],
              phone_model(request.headers.get("User-Agent")))
    return "", 204          # logging only: the app never waits on or shows this
