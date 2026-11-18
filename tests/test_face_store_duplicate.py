"""face_store.complete_enrollment: duplicate check inside the save RPC, and the fallback without the migration."""
import unittest

import numpy as np

from app.services import face_store

TEMPLATES = [{"embedding": np.ones(512, np.float32) / np.sqrt(512), "det_score": .9, "face_px": 200,
              "yaw_deg": 0.0, "pose": "frontal"}]


class _Client:
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = []

    def rpc(self, name, params):
        self.calls.append((name, dict(params)))
        error = self.errors.pop(0) if self.errors else None
        client = self

        class _Call:
            def execute(self):
                if error:
                    raise error
                return type("R", (), {"data": "enrollment-id"})()
        return _Call()


def save(client, threshold=0.5):
    return face_store.complete_enrollment(client, "s1", "m", "c", "h", None, TEMPLATES, dup_threshold=threshold)


class CompleteEnrollmentTests(unittest.TestCase):
    def test_threshold_is_sent(self):
        client = _Client([])
        self.assertEqual(save(client), "enrollment-id")
        self.assertEqual(client.calls[0][1]["p_dup_threshold"], 0.5)

    def test_no_threshold_keeps_the_old_call(self):
        client = _Client([])
        save(client, threshold=None)
        self.assertNotIn("p_dup_threshold", client.calls[0][1])

    def test_duplicate_raises_with_detail(self):
        err = Exception("{'code': '23505', 'message': 'duplicate_face', "
                        "'details': 'matched_student=7d1c0b9e-1111-2222-3333-444455556666 similarity=0.8731'}")
        with self.assertRaises(face_store.DuplicateFace) as ctx:
            save(_Client([err]))
        self.assertEqual(ctx.exception.detail, {"matched_student": "7d1c0b9e-1111-2222-3333-444455556666",
                                                "similarity": 0.8731})

    def test_database_without_the_migration_falls_back(self):
        err = Exception("{'code': 'PGRST202', 'message': 'Could not find the function public.complete_face_enrollment'}")
        client = _Client([err])
        with self.assertLogs("smartcheck.enrollment", "WARNING"):
            self.assertEqual(save(client), "enrollment-id")
        self.assertEqual(len(client.calls), 2)
        self.assertNotIn("p_dup_threshold", client.calls[1][1])

    def test_other_errors_are_not_swallowed(self):
        with self.assertRaises(RuntimeError):
            save(_Client([RuntimeError("already_enrolled")]))


if __name__ == "__main__":
    unittest.main()
