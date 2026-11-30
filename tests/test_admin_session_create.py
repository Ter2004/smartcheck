"""Phase 2 (2026-11-30): an admin creates a one-off session on a chosen date and time."""
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from flask import Flask

from app import scheduler
from app.routes import admin
from tests.test_scheduler_expiry import MemoryDB, session


class SessionCreateTests(unittest.TestCase):
    def setUp(self):
        self.web = Flask(__name__)
        self.web.secret_key = 'test'
        self.db = MagicMock()
        self.db.table.return_value.select.return_value.eq.return_value.maybe_single.return_value \
            .execute.return_value = SimpleNamespace(data={'code': 'TEST1', 'name': 'Test'})
        self.inserted = []
        self.db.table.return_value.insert.side_effect = lambda row: self.inserted.append(row) or MagicMock()

    def post(self, **form):
        data = dict(course_id='c1', beacon_id='b1', date='2099-01-05',
                    start_time='09:00', end_time='10:30', **{})
        data.update(form)
        with self.web.test_request_context('/admin/sessions/create', method='POST', data=data), \
                patch.object(admin, 'supabase_admin', self.db), \
                patch.object(admin, 'url_for', return_value='/admin/sessions'), \
                patch.object(admin, 'flash') as flash:
            admin.session_create.__wrapped__.__wrapped__.__wrapped__()
            return flash.call_args[0]

    def test_valid_session_stores_start_and_planned_end_in_utc(self):
        message, category = self.post()
        self.assertEqual(category, 'success')
        row = self.inserted[0]
        self.assertEqual(row['start_time'], '2099-01-05T02:00:00+00:00')
        self.assertEqual(row['planned_end'], '2099-01-05T03:30:00+00:00')
        self.assertFalse(row['is_open'])
        self.assertEqual(row['title'], 'TEST1 2099-01-05 (09:00–10:30)')

    def test_end_before_start_is_rejected(self):
        _, category = self.post(start_time='10:00', end_time='09:00')
        self.assertEqual(category, 'danger')
        self.assertEqual(self.inserted, [])

    def test_past_time_is_rejected(self):
        _, category = self.post(date='2020-01-01')
        self.assertEqual(category, 'danger')
        self.assertEqual(self.inserted, [])

    def test_missing_time_is_rejected(self):
        _, category = self.post(end_time='')
        self.assertEqual(category, 'danger')
        self.assertEqual(self.inserted, [])


class OneOffCloseTests(unittest.TestCase):
    def setUp(self):
        scheduler._warned_unmatched.clear()

    def run_at(self, now, row):
        scheduler._close_expired_sessions(MemoryDB([row], []), datetime.fromisoformat(now))
        return row

    def test_open_one_off_session_closes_at_planned_end(self):
        row = self.run_at('2026-09-21T08:00:00+00:00',
                          session(planned_end='2026-09-21T07:30:00+00:00'))
        self.assertFalse(row['is_open'])
        self.assertEqual(row['end_time'], '2026-09-21T07:30:00+00:00')

    def test_one_off_session_stays_open_before_planned_end(self):
        row = self.run_at('2026-09-21T07:00:00+00:00',
                          session(planned_end='2026-09-21T07:30:00+00:00'))
        self.assertTrue(row['is_open'])


if __name__ == '__main__':
    unittest.main()
