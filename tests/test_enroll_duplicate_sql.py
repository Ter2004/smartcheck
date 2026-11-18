"""20261118_enroll_duplicate_in_transaction.sql on a throwaway pgvector Postgres.

Runs only with SMARTCHECK_TEST_PG_DSN (see tests/test_face_stack_v2_sql.py).
"""
import json
import threading
import unittest
from pathlib import Path

from tests.test_face_stack_v2_sql import DSN, MIGRATION as BASE_MIGRATION, STUBS, _unit

MIGRATION = Path(__file__).resolve().parent.parent / "database" / "migrations" / "20261118_enroll_duplicate_in_transaction.sql"
MODEL = "buffalo_l/w600k_r50"


@unittest.skipUnless(DSN, "SMARTCHECK_TEST_PG_DSN not set (needs a throwaway pgvector Postgres)")
class EnrollDuplicateSqlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import psycopg2
        cls.conn = psycopg2.connect(DSN)
        cls.conn.autocommit = True
        with cls.conn.cursor() as cur:
            cur.execute(STUBS)
            cur.execute(BASE_MIGRATION.read_text(encoding="utf-8"))
            cur.execute(MIGRATION.read_text(encoding="utf-8"))
            cur.execute(MIGRATION.read_text(encoding="utf-8"))      # safe to run again

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def setUp(self):
        with self.conn.cursor() as cur:
            cur.execute("DELETE FROM public.face_enrollments")

    def _student(self, conn=None):
        with (conn or self.conn).cursor() as cur:
            cur.execute("INSERT INTO public.users DEFAULT VALUES RETURNING id")
            uid = cur.fetchone()[0]
            cur.execute("INSERT INTO public.consent_logs (user_id) VALUES (%s) RETURNING id", (uid,))
            return uid, cur.fetchone()[0]

    @staticmethod
    def _templates(seeds):
        from app.services.face_store import vector_literal
        return json.dumps([{"embedding": json.loads(vector_literal(_unit(s))), "det_score": 0.8,
                            "face_px": 200, "yaw_deg": 0.0, "pose": "frontal"} for s in seeds])

    def _complete(self, cur, uid, consent, seeds, threshold):
        cur.execute("SELECT public.complete_face_enrollment(%s, %s, %s, 'h', NULL, %s::jsonb, %s)",
                    (uid, MODEL, consent, self._templates(seeds), threshold))
        return cur.fetchone()[0]

    def _count(self, uid):
        with self.conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM public.face_enrollments WHERE student_id = %s", (uid,))
            return cur.fetchone()[0]

    def test_only_the_seven_argument_function_remains(self):
        with self.conn.cursor() as cur:
            cur.execute("SELECT count(*), max(pronargs) FROM pg_proc WHERE proname = 'complete_face_enrollment'")
            self.assertEqual(cur.fetchone(), (1, 7))
            cur.execute("SELECT has_function_privilege('anon', 'public.complete_face_enrollment(uuid,text,uuid,text,text,jsonb,double precision)', 'EXECUTE')")
            self.assertFalse(cur.fetchone()[0])

    def test_same_face_on_a_second_account_is_refused_and_nothing_saved(self):
        import psycopg2
        a, ca = self._student()
        b, cb = self._student()
        with self.conn.cursor() as cur:
            self._complete(cur, a, ca, [1, 2, 3], 0.5)
            with self.assertRaises(psycopg2.Error) as ctx:
                self._complete(cur, b, cb, [2, 9, 10], 0.5)       # template 2 is a's
        self.assertIn("duplicate_face", str(ctx.exception))
        self.assertIn(f"matched_student={a}", ctx.exception.diag.message_detail)
        self.assertEqual(self._count(b), 0)

    def test_different_faces_both_enroll(self):
        a, ca = self._student()
        b, cb = self._student()
        with self.conn.cursor() as cur:
            self._complete(cur, a, ca, [1, 2, 3], 0.5)
            self._complete(cur, b, cb, [11, 12, 13], 0.5)
        self.assertEqual((self._count(a), self._count(b)), (1, 1))

    def test_null_threshold_skips_the_check(self):
        a, ca = self._student()
        b, cb = self._student()
        with self.conn.cursor() as cur:
            self._complete(cur, a, ca, [1, 2, 3], None)
            self._complete(cur, b, cb, [1, 2, 3], None)
        self.assertEqual(self._count(b), 1)

    def test_two_accounts_at_the_same_moment_only_one_is_saved(self):
        """A holds the lock (not committed); B waits, then sees A's enrollment and is refused."""
        import psycopg2
        a, ca = self._student()
        b, cb = self._student()
        conn_a, conn_b = psycopg2.connect(DSN), psycopg2.connect(DSN)
        self.addCleanup(conn_a.close)
        self.addCleanup(conn_b.close)
        cur_a = conn_a.cursor()
        self._complete(cur_a, a, ca, [5, 6, 7], 0.5)          # transaction still open
        outcome = {}

        def enroll_b():
            try:
                with conn_b.cursor() as cur:
                    self._complete(cur, b, cb, [5, 6, 7], 0.5)
                conn_b.commit()
                outcome["b"] = "saved"
            except psycopg2.Error as e:
                conn_b.rollback()
                outcome["b"] = str(e)

        t = threading.Thread(target=enroll_b)
        t.start()
        t.join(1.0)
        self.assertTrue(t.is_alive(), "B should wait for A's lock")
        conn_a.commit()
        t.join(10)
        self.assertIn("duplicate_face", outcome["b"])
        self.assertEqual((self._count(a), self._count(b)), (1, 0))


if __name__ == "__main__":
    unittest.main()
