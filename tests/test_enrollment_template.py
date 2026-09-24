from html.parser import HTMLParser
from pathlib import Path
import unittest

from flask import Flask, render_template, session


class Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.steps = []
        self.ids = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if 'step' in attrs.get('class', '').split():
            self.steps.append(attrs.get('id'))


class EnrollmentTemplateTests(unittest.TestCase):
    def test_real_template_renders_four_steps_in_both_modes(self):
        templates = Path(__file__).resolve().parents[1] / 'app' / 'templates'
        web = Flask(__name__, template_folder=str(templates))
        web.secret_key = 'test'
        # URL generation is unrelated to template rendering; render the actual
        # enrollment template and base layout, not a mocked render_template.
        web.jinja_env.globals['url_for'] = lambda endpoint, **kw: '/' + endpoint
        for mode in ('classic', 'circular'):
            with self.subTest(mode=mode), web.test_request_context('/student/enroll'):
                session.update(user_id='student', user_role='student')
                html = render_template('student/enroll_face.html', flow_mode=mode,
                                       already_enrolled=False, can_enroll_face=True)
                dom = Elements()
                dom.feed(html)
                capture = 'stepCircular' if mode == 'circular' else 'step4'
                self.assertEqual(dom.steps, ['step1', 'stepLightCheck', 'step3', capture])
                self.assertEqual(len(dom.ids), len(set(dom.ids)))
                self.assertNotIn('videoEarCheck', dom.ids)
                self.assertNotIn('dot5', dom.ids)
                self.assertIn('videoLiveness', dom.ids)
                self.assertEqual('videoCircular' in dom.ids, mode == 'circular')
                self.assertEqual('btnStartCapture' in dom.ids, mode == 'classic')


if __name__ == '__main__':
    unittest.main()
