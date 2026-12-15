"""
Tests for FalsifyX Requirement 5: Dedicated Image and Video History Page.

Verifies:
- Unauthenticated access to /history redirects to /login (302)
- Authenticated access to /history returns 200 OK with expected structure
- Total, image, and video detection counts reflect actual user data
- User isolation: User A's history is not exposed to User B
- Embedded JSON data is well-formed and matches user records
- Navigation links between Dashboard and History page are present
"""

import json
import os
import shutil
import tempfile
import unittest
from app.main import create_app
import app.routes as routes_module


class TestHistoryPage(unittest.TestCase):
    """Test suite for the dedicated history page route and user isolation."""

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.app.config['WTF_CSRF_ENABLED'] = False
        cls.client = cls.app.test_client()

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.original_history_file = routes_module.USER_HISTORY_FILE
        self.test_history_file = os.path.join(self.test_dir, 'user_history.json')
        routes_module.USER_HISTORY_FILE = self.test_history_file

    def tearDown(self):
        routes_module.USER_HISTORY_FILE = self.original_history_file
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_unauthenticated_history_page_redirects(self):
        """Unauthenticated GET /history must redirect to /login."""
        with self.client.session_transaction() as sess:
            sess.clear()

        response = self.client.get('/history')
        self.assertEqual(response.status_code, 302)
        self.assertIn('/login', response.headers.get('Location', ''))

    def test_authenticated_history_page_success(self):
        """Authenticated GET /history must return 200 OK with dedicated page elements."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'user_history_tester'
            sess['username'] = 'user_history_tester'

        response = self.client.get('/history')
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)

        self.assertIn('Detection History', html)
        self.assertIn('dedicatedHistoryGrid', html)
        self.assertIn('historySearchInput', html)
        self.assertIn('historyModalityFilter', html)
        self.assertIn('historyPredictionFilter', html)
        self.assertIn('historySortOrder', html)
        self.assertIn('resetHistoryFiltersBtn', html)
        self.assertIn('Back to Detection Lab', html)

    def test_history_counts_reflect_actual_records(self):
        """Dedicated history page statistics must accurately reflect actual user records."""
        user_id = 'metrics_user'
        routes_module.record_user_analysis(user_id, 'img_001', {
            'media_type': 'image', 'filename': 'face1.jpg', 'predicted_class_id': 0
        })
        routes_module.record_user_analysis(user_id, 'img_002', {
            'media_type': 'image', 'filename': 'face2.png', 'predicted_class_id': 1
        })
        routes_module.record_user_analysis(user_id, 'vid_001', {
            'media_type': 'video', 'filename': 'clip.mp4', 'predicted_class_id': 2
        })

        with self.client.session_transaction() as sess:
            sess['user_id'] = user_id
            sess['username'] = user_id

        response = self.client.get('/history')
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)

        self.assertIn('id="historyTotalCount">3</span>', html)
        self.assertIn('id="historyImageCount">2</span>', html)
        self.assertIn('id="historyVideoCount">1</span>', html)

    def test_history_page_user_isolation(self):
        """User A's records must never appear in User B's history page."""
        user_alice = 'alice_private'
        user_bob = 'bob_isolated'

        # Record analysis for Alice
        routes_module.record_user_analysis(user_alice, 'alice_secret_123', {
            'media_type': 'image', 'filename': 'confidential_alice.png', 'predicted_class_id': 1
        })

        # Bob logs in and checks /history
        with self.client.session_transaction() as sess:
            sess['user_id'] = user_bob
            sess['username'] = user_bob

        response = self.client.get('/history')
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)

        self.assertNotIn('confidential_alice.png', html)
        self.assertNotIn('alice_secret_123', html)
        self.assertIn('id="historyTotalCount">0</span>', html)

    def test_embedded_initial_json_validity(self):
        """The embedded #initialHistoryData JSON script must be valid and contain user records."""
        user_id = 'json_test_user'
        routes_module.record_user_analysis(user_id, 'rec_json_1', {
            'media_type': 'image', 'filename': 'test_pic.jpg', 'predicted_class_id': 0
        })

        with self.client.session_transaction() as sess:
            sess['user_id'] = user_id
            sess['username'] = user_id

        response = self.client.get('/history')
        html = response.get_data(as_text=True)

        # Extract content between <script id="initialHistoryData" type="application/json"> and </script>
        start_tag = '<script id="initialHistoryData" type="application/json">'
        end_tag = '</script>'
        start_idx = html.find(start_tag) + len(start_tag)
        end_idx = html.find(end_tag, start_idx)
        raw_json = html[start_idx:end_idx].strip()

        parsed = json.loads(raw_json)
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]['id'], 'rec_json_1')
        self.assertEqual(parsed[0]['filename'], 'test_pic.jpg')


if __name__ == '__main__':
    unittest.main()

