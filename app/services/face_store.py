"""Reads and writes of the v2 face tables (face_enrollments, face_templates).

All calls go through the service-role client, the only role with access
(database/migrations/20261019_face_stack_v2.sql). Embeddings travel as
pgvector text literals ("[0.01,...]") and come back the same way.
"""
import json

import numpy as np


def vector_literal(embedding):
    """pgvector text form of a 512-D embedding, float32 like the column stores."""
    return "[" + ",".join(repr(float(v)) for v in np.asarray(embedding, dtype=np.float32).ravel()) + "]"


def parse_vector(value):
    """A pgvector value from PostgREST (text "[...]" or a list) as a float32 array."""
    if isinstance(value, str):
        value = json.loads(value)
    return np.asarray(value, dtype=np.float32)


def load_enrollment(client, student_id):
    """The student's v2 enrollment with its templates, or None."""
    res = (client.table("face_enrollments")
           .select("id, model_version, status, integrity_hash, thumbnail_path, "
                   "face_templates(embedding, pose, det_score, face_px, yaw_deg)")
           .eq("student_id", student_id)
           .maybe_single()
           .execute())
    row = res.data if res else None
    if not row:
        return None
    row["templates"] = [parse_vector(t["embedding"]) for t in (row.pop("face_templates", None) or [])]
    return row


def is_enrolled(client, student_id, model_version):
    res = (client.table("face_enrollments")
           .select("status, model_version")
           .eq("student_id", student_id)
           .maybe_single()
           .execute())
    row = res.data if res else None
    return bool(row and row.get("status") == "completed" and row.get("model_version") == model_version)


def match_duplicates(client, embedding, model_version, exclude_student, limit=5):
    """[(student_id, similarity)] of the closest other completed enrollments, best first."""
    res = client.rpc("match_face_templates", {
        "p_embedding": vector_literal(embedding),
        "p_model_version": model_version,
        "p_exclude_student": exclude_student,
        "p_limit": limit,
    }).execute()
    return [(r["student_id"], float(r["similarity"])) for r in (res.data or [])]


class DuplicateFace(Exception):
    """complete_face_enrollment refused: a template matches another student's enrollment."""

    def __init__(self, detail):
        super().__init__("duplicate_face")
        self.detail = detail          # {"matched_student": ..., "similarity": ...} when the DB said


def _duplicate_detail(error):
    import re
    text = str(error)
    m = re.search(r"matched_student=([0-9a-f-]+) similarity=([0-9.]+)", text)
    return {"matched_student": m.group(1), "similarity": float(m.group(2))} if m else {}


def complete_enrollment(client, student_id, model_version, consent_id, integrity_hash,
                        thumbnail_path, templates, dup_threshold=None):
    """One transaction (RPC): enrollment row + templates, then status=completed. Returns its id.

    dup_threshold: the 1:N duplicate check runs again inside that transaction, under
    a lock, so two accounts enrolling the same face at once cannot both be saved
    (migration 20261118). Raises DuplicateFace. A database without that migration
    has only the six-argument function; the call then falls back to it (logged).
    """
    payload = [{
        "embedding": [float(v) for v in np.asarray(t["embedding"], dtype=np.float32)],
        "det_score": t.get("det_score"), "face_px": t.get("face_px"),
        "yaw_deg": t.get("yaw_deg"), "pose": t.get("pose"),
    } for t in templates]
    params = {
        "p_student_id": student_id, "p_model_version": model_version,
        "p_consent_id": consent_id, "p_integrity_hash": integrity_hash,
        "p_thumbnail_path": thumbnail_path, "p_templates": payload,
    }
    if dup_threshold is None:
        return client.rpc("complete_face_enrollment", params).execute().data
    try:
        return client.rpc("complete_face_enrollment", {**params, "p_dup_threshold": dup_threshold}).execute().data
    except Exception as error:
        text = str(error)
        if "duplicate_face" in text:
            raise DuplicateFace(_duplicate_detail(error)) from error
        if "PGRST202" in text or "Could not find the function" in text:
            import logging
            logging.getLogger("smartcheck.enrollment").warning(
                "[ENROLL] complete_face_enrollment has no p_dup_threshold: apply "
                "database/migrations/20261118_enroll_duplicate_in_transaction.sql")
            return client.rpc("complete_face_enrollment", params).execute().data
        raise


def delete_enrollment(client, student_id):
    """Remove the student's v2 enrollment; templates go with it (ON DELETE CASCADE)."""
    client.table("face_enrollments").delete().eq("student_id", student_id).execute()
