"""
Tests for FalsifyX Requirement 4: Individual Image and Video History Viewing and Deletion.

Verifies:
- Server-side authentication checks (401 on unauthenticated access)
- User history retrieval and partitioning (image / video)
- Successful deletion of own records (200 status code, state updated)
- Cross-user deletion prevention (403 Forbidden when User A attempts to delete User B's record)
- Non-existent record deletion handling (404 Not Found)
- Malformed record ID validation (400 Bad Request)
- History list size capping (50 records maximum)
"""

import json
import os
import shutil
import tempfile
import unittest
from app.main import create_app
from config import Config
import app.routes as routes_module


class TestHistoryManagement(unittest.TestCase):
    """Test suite for user history viewing, persistence, and deletion security."""

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.app.config['WTF_CSRF_ENABLED'] = False
        cls.client = cls.app.test_client()

    def setUp(self):
        # Create a temporary directory for test history storage
        self.test_dir = tempfile.mkdtemp()
        self.original_history_file = routes_module.USER_HISTORY_FILE
        self.test_history_file = os.path.join(self.test_dir, 'user_history.json')
        routes_module.USER_HISTORY_FILE = self.test_history_file

    def tearDown(self):
        routes_module.USER_HISTORY_FILE = self.original_history_file
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_unauthenticated_api_access(self):
        """Unauthenticated requests to /api/history and delete endpoints must return 401."""
        # Ensure session is empty
        with self.client.session_transaction() as sess:
            sess.clear()

        # GET /api/history
        resp_get = self.client.get('/api/history')
        self.assertEqual(resp_get.status_code, 401)
        data = resp_get.get_json()
        self.assertEqual(data.get('status'), 'error')

        # POST /api/history/delete/test_id
        resp_post = self.client.post('/api/history/delete/test_id')
        self.assertEqual(resp_post.status_code, 401)

        # DELETE /api/history/test_id
        resp_del = self.client.delete('/api/history/test_id')
        self.assertEqual(resp_del.status_code, 401)

    def test_authenticated_get_empty_history(self):
        """Authenticated user with no history receives empty lists and 200 OK."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'user_empty'
            sess['username'] = 'user_empty'

        response = self.client.get('/api/history')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data.get('status'), 'success')
        self.assertEqual(data.get('total'), 0)
        self.assertEqual(data.get('history', {}).get('image'), [])
        self.assertEqual(data.get('history', {}).get('video'), [])

    def test_record_analysis_and_retrieval(self):
        """User records are correctly persisted and partitioned into image and video."""
        user_id = 'analyst_1'
        img_payload = {
            'media_type': 'image',
            'filename': 'sample_face.png',
            'architecture': 'Vision Transformer (ViT-B/16)',
            'predicted_class_id': 1,
            'predicted_class_label': 'AI-generated',
            'confidence': 0.942,
            'inference_duration_ms': 18.5,
            'scores': {'Real': 0.03, 'AI-generated': 0.942, 'Manipulated': 0.028},
            'probabilities': [0.03, 0.942, 0.028]
        }
        vid_payload = {
            'media_type': 'video',
            'filename': 'sample_clip.mp4',
            'architecture': 'EfficientNet-B0 + GRU',
            'predicted_class_id': 0,
            'predicted_class_label': 'Real',
            'confidence': 0.985,
            'inference_duration_ms': 42.1,
            'scores': {'Real': 0.985, 'AI-generated': 0.01, 'Manipulated': 0.005},
            'probabilities': [0.985, 0.01, 0.005]
        }

        routes_module.record_user_analysis(user_id, 'img_rec_001', img_payload)
        routes_module.record_user_analysis(user_id, 'vid_rec_002', vid_payload)

        with self.client.session_transaction() as sess:
            sess['user_id'] = user_id
            sess['username'] = user_id

        response = self.client.get('/api/history')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data.get('status'), 'success')
        self.assertEqual(data.get('total'), 2)

        images = data['history']['image']
        videos = data['history']['video']
        self.assertEqual(len(images), 1)
        self.assertEqual(len(videos), 1)

        self.assertEqual(images[0]['id'], 'img_rec_001')
        self.assertEqual(images[0]['filename'], 'sample_face.png')
        self.assertEqual(images[0]['predicted_class_label'], 'AI-generated')

        self.assertEqual(videos[0]['id'], 'vid_rec_002')
        self.assertEqual(videos[0]['filename'], 'sample_clip.mp4')
        self.assertEqual(videos[0]['predicted_class_label'], 'Real')

    def test_delete_own_record_success(self):
        """User can delete their own history record via POST /api/history/delete/<id> and DELETE /api/history/<id>."""
        user_id = 'user_deleter'
        payload = {
            'media_type': 'image',
            'filename': 'delete_me.png',
            'predicted_class_id': 0,
            'predicted_class_label': 'Real',
            'confidence': 0.88
        }
        routes_module.record_user_analysis(user_id, 'rec_del_100', payload)
        routes_module.record_user_analysis(user_id, 'rec_keep_200', payload)

        with self.client.session_transaction() as sess:
            sess['user_id'] = user_id
            sess['username'] = user_id

        # Delete rec_del_100
        del_resp = self.client.post('/api/history/delete/rec_del_100')
        self.assertEqual(del_resp.status_code, 200)
        del_data = del_resp.get_json()
        self.assertEqual(del_data.get('status'), 'success')
        self.assertEqual(del_data.get('deleted_id'), 'rec_del_100')

        # Verify only rec_keep_200 remains
        get_resp = self.client.get('/api/history')
        get_data = get_resp.get_json()
        self.assertEqual(get_data.get('total'), 1)
        self.assertEqual(get_data['history']['image'][0]['id'], 'rec_keep_200')

        # Also test HTTP DELETE method on rec_keep_200
        del2_resp = self.client.delete('/api/history/rec_keep_200')
        self.assertEqual(del2_resp.status_code, 200)
        self.assertEqual(self.client.get('/api/history').get_json().get('total'), 0)

    def test_cross_user_deletion_prevention(self):
        """User A cannot delete User B's record; must return 403 Forbidden."""
        user_a = 'alice'
        user_b = 'bob'
        payload = {
            'media_type': 'image',
            'filename': 'alice_secret.png',
            'predicted_class_id': 2,
            'predicted_class_label': 'Manipulated'
        }
        routes_module.record_user_analysis(user_a, 'alice_rec_777', payload)

        # Authenticate as Bob
        with self.client.session_transaction() as sess:
            sess['user_id'] = user_b
            sess['username'] = user_b

        # Bob attempts to delete Alice's record
        resp = self.client.post('/api/history/delete/alice_rec_777')
        self.assertEqual(resp.status_code, 403)
        data = resp.get_json()
        self.assertEqual(data.get('status'), 'error')
        self.assertIn('Forbidden', data.get('error'))

        # Verify Alice's record is intact
        alice_history = routes_module.load_user_history()['users'][user_a]['history']
        self.assertEqual(len(alice_history), 1)
        self.assertEqual(alice_history[0]['id'], 'alice_rec_777')

    def test_delete_nonexistent_record(self):
        """Attempting to delete a non-existent record returns 404 Not Found."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'user_test'
            sess['username'] = 'user_test'

        resp = self.client.post('/api/history/delete/non_existent_rec_999')
        self.assertEqual(resp.status_code, 404)
        data = resp.get_json()
        self.assertEqual(data.get('status'), 'error')
        self.assertIn('not found', data.get('error').lower())

    def test_delete_malformed_record_id(self):
        """Malformed record IDs (path traversal or special chars) return 400 Bad Request."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'user_test'
            sess['username'] = 'user_test'

        malformed_ids = ['..', '../secret', 'bad id with spaces', 'id$with*symbols!', 'a' * 65]
        for bad_id in malformed_ids:
            resp, status = routes_module.delete_user_analysis('user_test', bad_id)
            self.assertEqual(status, 400, f"Expected 400 for bad id '{bad_id}', got {status}")
            self.assertEqual(resp.get('status'), 'error')

    def test_history_capping_to_50_items(self):
        """User history is automatically capped at 50 records."""
        user_id = 'busy_user'
        for i in range(55):
            routes_module.record_user_analysis(
                user_id,
                f"rec_{i}",
                {'media_type': 'image', 'filename': f"file_{i}.jpg", 'predicted_class_id': 0}
            )

        history_data = routes_module.load_user_history()
        user_records = history_data['users'][user_id]['history']
        self.assertEqual(len(user_records), 50)
        # Most recent record (rec_54) should be at the front
        self.assertEqual(user_records[0]['id'], 'rec_54')


if __name__ == '__main__':
    unittest.main()

