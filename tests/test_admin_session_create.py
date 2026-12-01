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

    def test_goes_back_to_the_course_page(self):
        """Make-up classes are made on the course page (2026-12-01), so it returns there."""
        data = dict(course_id='c1', beacon_id='b1', date='2099-01-05', start_time='09:00', end_time='10:30')
        with self.web.test_request_context('/admin/sessions/create', method='POST', data=data), \
                patch.object(admin, 'supabase_admin', self.db), \
                patch.object(admin, 'url_for', side_effect=lambda ep, **kw: f'{ep}:{kw}') as url_for, \
                patch.object(admin, 'flash'):
            response = admin.session_create.__wrapped__.__wrapped__.__wrapped__()
        self.assertEqual(response.location, "admin.course_detail:{'course_id': 'c1'}")


class ScheduleAddTests(unittest.TestCase):
    """Adding today's schedule creates today's class at once (2026-12-01)."""

    def add(self, day, created=('TEST2 อังคาร',), end='18:00'):
        web = Flask(__name__)
        web.secret_key = 'test'
        data = dict(day_of_week=str(day), start_time='16:53', end_time=end, beacon_id='b1')
        with web.test_request_context('/admin/courses/c1/schedules/add', method='POST', data=data),                 patch.object(admin, 'supabase_admin', MagicMock()),                 patch.object(admin, 'url_for', return_value='/x'),                 patch.object(scheduler, 'auto_manage_sessions', return_value=list(created)) as tick,                 patch.object(admin, 'flash') as flash:
            admin.schedule_add.__wrapped__.__wrapped__.__wrapped__('c1')
        return tick, flash.call_args[0][0]

    def test_todays_schedule_runs_a_tick_now(self):
        today = datetime.now(scheduler.TZ_THAI).weekday()
        tick, message = self.add(today)
        tick.assert_called_once_with()
        self.assertIn('สร้างคาบของวันนี้แล้ว', message)

    def test_end_before_start_is_refused(self):
        """2026-12-01: 20:34-13:34 was saved and broke the scheduler tick."""
        today = datetime.now(scheduler.TZ_THAI).weekday()
        tick, message = self.add(today, end='13:34')
        tick.assert_not_called()
        self.assertIn('ต้องหลังเวลาเริ่ม', message)

    def test_another_day_waits_for_its_day(self):
        other = (datetime.now(scheduler.TZ_THAI).weekday() + 1) % 7
        tick, message = self.add(other)
        tick.assert_not_called()
        self.assertEqual(message, 'เพิ่มตารางเรียนสำเร็จ')


class Rows:
    """Tables as lists, with the filters schedule_delete uses; delete() removes rows."""

    def __init__(self, **tables):
        self.tables = tables

    def table(self, name):
        db, tests, state = self, [], {}

        class Q:
            def select(self, *_):
                return self

            def eq(self, k, v):
                tests.append(lambda r: r.get(k) == v)
                return self

            def neq(self, k, v):
                tests.append(lambda r: r.get(k) != v)
                return self

            def in_(self, k, vs):
                tests.append(lambda r: r.get(k) in vs)
                return self

            def maybe_single(self):
                state['one'] = True
                return self

            def delete(self):
                state['delete'] = True
                return self

            def execute(self):
                rows = db.tables.setdefault(name, [])
                hits = [r for r in rows if all(t(r) for t in tests)]
                if state.get('delete'):
                    db.tables[name] = [r for r in rows if r not in hits]
                if state.get('one'):
                    return SimpleNamespace(data=hits[0] if hits else None)
                return SimpleNamespace(data=hits)
        return Q()


class ScheduleDeleteTests(unittest.TestCase):
    """Deleting a weekly time deletes every class made from it (owner decision 2026-12-01)."""
    TUE_1632 = {'id': 'sch1', 'course_id': 'c1', 'day_of_week': 1, 'start_time': '16:32:00'}

    def delete(self, schedules, sessions):
        self.db = Rows(schedules=schedules, sessions=sessions, audit_logs=[])
        web = Flask(__name__)
        web.secret_key = 'test'
        with web.test_request_context('/admin/courses/c1/schedules/sch1/delete', method='POST'), \
                patch.object(admin, 'supabase_admin', self.db), \
                patch.object(admin, 'url_for', return_value='/x'), \
                patch.object(admin, 'log_audit_event'), \
                patch.object(admin, 'session', {'user_id': 'admin-1'}), \
                patch.object(admin, 'flash') as flash:
            admin.schedule_delete.__wrapped__.__wrapped__.__wrapped__('c1', 'sch1')
        return flash.call_args[0][0]

    def test_every_class_of_that_time_goes_too(self):
        sessions = [{'id': 'a', 'course_id': 'c1', 'start_time': '2026-12-01T09:32:00+00:00'},   # Tue 16:32 today
                    {'id': 'b', 'course_id': 'c1', 'start_time': '2026-11-24T09:32:00+00:00'},   # last week
                    {'id': 'c', 'course_id': 'c1', 'start_time': '2026-12-01T09:53:00+00:00'},   # Tue 16:53: another time
                    {'id': 'd', 'course_id': 'c2', 'start_time': '2026-12-01T09:32:00+00:00'}]   # another course
        message = self.delete([dict(self.TUE_1632)], sessions)
        self.assertEqual([s['id'] for s in self.db.tables['sessions']], ['c', 'd'])
        self.assertEqual(self.db.tables['schedules'], [])
        self.assertIn('2 คาบ', message)

    def test_a_time_another_schedule_still_has_keeps_its_classes(self):
        twin = dict(self.TUE_1632, id='sch2')
        sessions = [{'id': 'a', 'course_id': 'c1', 'start_time': '2026-12-01T09:32:00+00:00'}]
        self.delete([dict(self.TUE_1632), twin], sessions)
        self.assertEqual([s['id'] for s in self.db.tables['sessions']], ['a'])


class CourseSessionsSplitTests(unittest.TestCase):
    NOW = datetime.fromisoformat('2026-12-01T05:00:00+00:00')

    def test_open_and_coming_first_soonest_first_past_newest_first(self):
        rows = [
            {'id': 'old', 'start_time': '2026-11-24T02:00:00+00:00', 'end_time': '2026-11-24T05:00:00+00:00', 'is_open': False},
            {'id': 'now', 'start_time': '2026-12-01T02:00:00+00:00', 'end_time': None, 'is_open': True},
            {'id': 'makeup', 'start_time': '2026-12-04T06:00:00+00:00', 'end_time': None,
             'planned_end': '2026-12-04T08:00:00+00:00', 'is_open': False},
            {'id': 'last', 'start_time': '2026-11-30T02:00:00+00:00', 'end_time': '2026-11-30T05:00:00+00:00', 'is_open': False},
        ]
        # Monday 09:00 Thai time is the course's schedule (24 Nov, 30 Nov... are Mondays; 1 Dec is Tuesday).
        schedules = [{'day_of_week': 0, 'start_time': '09:00:00'}]
        coming, past = admin.split_course_sessions(rows, schedules, self.NOW)
        self.assertEqual([r['id'] for r in coming], ['now', 'makeup'])
        self.assertEqual([r['id'] for r in past], ['last', 'old'])
        makeup = coming[1]
        self.assertTrue(makeup['off_schedule'])
        self.assertEqual(makeup['end'], '2026-12-04T08:00:00+00:00')   # planned end until it closes
        self.assertFalse(past[0]['off_schedule'], 'Monday 09:00 matches the schedule')
        self.assertEqual(past[0]['end'], '2026-11-30T05:00:00+00:00')
        self.assertTrue(coming[0]['off_schedule'], 'Tuesday: no schedule (deleted, or a make-up)')

    def test_every_class_is_off_schedule_when_the_course_has_none(self):
        rows = [{'id': 'a', 'start_time': '2026-11-30T02:00:00+00:00', 'end_time': 'x', 'is_open': False}]
        _, past = admin.split_course_sessions(rows, [], self.NOW)
        self.assertTrue(past[0]['off_schedule'])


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
