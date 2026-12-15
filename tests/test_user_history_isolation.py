"""
Tests for FalsifyX Phase 24: User-Specific Detection History Isolation.

Verifies:
1. New user starts with empty history.
2. User A sees their own image history.
3. User B sees their own image history.
4. User A cannot see User B's history.
5. User B cannot see User A's history.
6. Video history isolation.
7. Dashboard count isolation.
8. History detail authorization (403 for cross-user direct access).
9. Image media access authorization (403 for unauthorized media streaming).
10. Video media access authorization (403 for unauthorized video streaming).
11. History deletion authorization (403 when User B attempts to delete User A's record).
12. Legacy praveen history preservation.
13. New users cannot see legacy praveen history.
14. Restart persistence of per-user ownership.
15. Unassigned legacy records are not exposed (403 on direct access).
"""

import json
import os
import shutil
import tempfile
import unittest
from werkzeug.security import generate_password_hash
from app.main import create_app
from config import Config
import app.routes as routes_module


class TestUserHistoryIsolation(unittest.TestCase):
    """Test suite for strict per-user detection history isolation and IDOR prevention."""

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.app.config['WTF_CSRF_ENABLED'] = False

    def setUp(self):
        # Create an isolated temporary test sandbox for credentials, history, and media
        self.test_dir = tempfile.mkdtemp(prefix="falsifyx_test_isolation_")
        self.test_instance_dir = os.path.join(self.test_dir, 'instance')
        self.test_upload_dir = os.path.join(self.test_dir, 'uploads')
        self.test_media_dir = os.path.join(self.test_dir, 'media')
        os.makedirs(self.test_instance_dir, exist_ok=True)
        os.makedirs(self.test_upload_dir, exist_ok=True)
        os.makedirs(os.path.join(self.test_media_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(self.test_media_dir, 'videos'), exist_ok=True)

        self.orig_history_file = routes_module.USER_HISTORY_FILE
        self.orig_cred_file = routes_module.USER_CREDENTIALS_FILE
        self.orig_upload_folder = Config.UPLOAD_FOLDER
        self.orig_media_folder = getattr(Config, 'PRIVATE_MEDIA_FOLDER', None)

        self.test_history_file = os.path.join(self.test_upload_dir, 'user_history.json')
        self.test_cred_file = os.path.join(self.test_instance_dir, 'users.json')

        routes_module.USER_HISTORY_FILE = self.test_history_file
        routes_module.USER_CREDENTIALS_FILE = self.test_cred_file
        Config.USER_CREDENTIALS_FILE = self.test_cred_file
        Config.UPLOAD_FOLDER = self.test_upload_dir
        Config.PRIVATE_MEDIA_FOLDER = self.test_media_dir

        # Fresh isolated client per test method
        self.client = self.app.test_client()

        # Initialize empty test credential and history storage
        with open(self.test_cred_file, 'w', encoding='utf-8') as f:
            json.dump({'users': {}}, f)
        with open(self.test_history_file, 'w', encoding='utf-8') as f:
            json.dump({'users': {}}, f)

        routes_module.sync_in_memory_users()

    def tearDown(self):
        routes_module.USER_HISTORY_FILE = self.orig_history_file
        routes_module.USER_CREDENTIALS_FILE = self.orig_cred_file
        Config.USER_CREDENTIALS_FILE = self.orig_cred_file
        Config.UPLOAD_FOLDER = self.orig_upload_folder
        if self.orig_media_folder:
            Config.PRIVATE_MEDIA_FOLDER = self.orig_media_folder
        elif hasattr(Config, 'PRIVATE_MEDIA_FOLDER'):
            delattr(Config, 'PRIVATE_MEDIA_FOLDER')
        routes_module.sync_in_memory_users()
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def _register_and_login(self, username, password='Password123!'):
        """Helper to register and authenticate a user in a fresh session."""
        self.client.get('/logout')
        reg_resp = self.client.post('/register', data={
            'username': username,
            'password': password,
            'confirm_password': password
        })
        self.assertEqual(reg_resp.status_code, 302)
        login_resp = self.client.post('/login', data={
            'username': username,
            'password': password
        })
        self.assertEqual(login_resp.status_code, 302)

    # -------------------------------------------------------------------------
    # 1. New user starts with empty history
    # -------------------------------------------------------------------------
    def test_new_user_starts_with_empty_history(self):
        """A newly registered user must start with exactly 0 history records and empty arrays."""
        self._register_and_login('brand_new_user')

        resp = self.client.get('/api/history')
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get('status'), 'success')
        self.assertEqual(data.get('total'), 0)
        self.assertEqual(data.get('history', {}).get('image'), [])
        self.assertEqual(data.get('history', {}).get('video'), [])

        # Verify HTML history page shows 0 count
        hist_page_resp = self.client.get('/history')
        self.assertEqual(hist_page_resp.status_code, 200)
        html = hist_page_resp.get_data(as_text=True)
        self.assertIn('id="historyTotalCount">0</span>', html)

        # Verify dashboard shows 0 count
        dash_resp = self.client.get('/dashboard')
        self.assertEqual(dash_resp.status_code, 200)
        dash_html = dash_resp.get_data(as_text=True)
        self.assertIn('id="totalAnalyses">0</div>', dash_html)

    # -------------------------------------------------------------------------
    # 2 & 3. Users see their own image history
    # -------------------------------------------------------------------------
    def test_user_a_sees_own_image_history(self):
        """User A sees their own recorded image analyses."""
        user_a = 'analyst_alice'
        self._register_and_login(user_a)

        payload_a = {
            'media_type': 'image',
            'filename': 'alice_sample.jpg',
            'predicted_class_id': 0,
            'predicted_class_label': 'Real',
            'confidence': 0.95
        }
        routes_module.record_user_analysis(user_a, 'analysis_a_101', payload_a)

        resp = self.client.get('/api/history')
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get('total'), 1)
        self.assertEqual(len(data['history']['image']), 1)
        self.assertEqual(data['history']['image'][0]['id'], 'analysis_a_101')
        self.assertEqual(data['history']['image'][0]['filename'], 'alice_sample.jpg')

    def test_user_b_sees_own_image_history(self):
        """User B sees their own recorded image analyses."""
        user_b = 'analyst_bob'
        self._register_and_login(user_b)

        payload_b = {
            'media_type': 'image',
            'filename': 'bob_sample.png',
            'predicted_class_id': 1,
            'predicted_class_label': 'AI-generated',
            'confidence': 0.89
        }
        routes_module.record_user_analysis(user_b, 'analysis_b_202', payload_b)

        resp = self.client.get('/api/history')
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get('total'), 1)
        self.assertEqual(len(data['history']['image']), 1)
        self.assertEqual(data['history']['image'][0]['id'], 'analysis_b_202')
        self.assertEqual(data['history']['image'][0]['filename'], 'bob_sample.png')

    # -------------------------------------------------------------------------
    # 4 & 5. Mutual Cross-User History Invisibility
    # -------------------------------------------------------------------------
    def test_user_a_cannot_see_user_b_history(self):
        """User A must never see User B's detection records via API or HTML page."""
        user_a = 'alice_secure'
        user_b = 'bob_secure'

        # Seed User B with a record
        routes_module.record_user_analysis(user_b, 'bob_classified_999', {
            'media_type': 'image',
            'filename': 'classified_bob_doc.jpg',
            'predicted_class_id': 2,
            'predicted_class_label': 'Manipulated'
        })

        # Log in as User A
        self._register_and_login(user_a)

        # Check API
        api_resp = self.client.get('/api/history')
        api_data = api_resp.get_json()
        self.assertEqual(api_data.get('total'), 0)
        self.assertNotIn('bob_classified_999', str(api_data))
        self.assertNotIn('classified_bob_doc.jpg', str(api_data))

        # Check HTML History page
        page_resp = self.client.get('/history')
        page_html = page_resp.get_data(as_text=True)
        self.assertNotIn('bob_classified_999', page_html)
        self.assertNotIn('classified_bob_doc.jpg', page_html)

    def test_user_b_cannot_see_user_a_history(self):
        """User B must never see User A's detection records via API or HTML page."""
        user_a = 'alice_isolated'
        user_b = 'bob_isolated'

        # Seed User A with records
        routes_module.record_user_analysis(user_a, 'alice_private_777', {
            'media_type': 'image',
            'filename': 'alice_confidential.png',
            'predicted_class_id': 1
        })

        # Log in as User B
        self._register_and_login(user_b)

        api_resp = self.client.get('/api/history')
        api_data = api_resp.get_json()
        self.assertEqual(api_data.get('total'), 0)
        self.assertNotIn('alice_private_777', str(api_data))
        self.assertNotIn('alice_confidential.png', str(api_data))

        page_resp = self.client.get('/history')
        page_html = page_resp.get_data(as_text=True)
        self.assertNotIn('alice_private_777', page_html)
        self.assertNotIn('alice_confidential.png', page_html)

    # -------------------------------------------------------------------------
    # 6. Video History Isolation
    # -------------------------------------------------------------------------
    def test_video_history_isolation(self):
        """Video detection records are strictly isolated between different users."""
        user_a = 'video_user_a'
        user_b = 'video_user_b'

        routes_module.record_user_analysis(user_a, 'vid_rec_a_01', {
            'media_type': 'video',
            'filename': 'alice_video.mp4',
            'predicted_class_id': 0,
            'predicted_class_label': 'Real'
        })
        routes_module.record_user_analysis(user_b, 'vid_rec_b_02', {
            'media_type': 'video',
            'filename': 'bob_video.mp4',
            'predicted_class_id': 2,
            'predicted_class_label': 'Manipulated'
        })

        # Authenticate as User A
        self._register_and_login(user_a)
        resp_a = self.client.get('/api/history').get_json()
        self.assertEqual(resp_a['total'], 1)
        self.assertEqual(len(resp_a['history']['video']), 1)
        self.assertEqual(resp_a['history']['video'][0]['id'], 'vid_rec_a_01')
        self.assertNotIn('bob_video.mp4', str(resp_a))

        # Switch to User B
        self._register_and_login(user_b)
        resp_b = self.client.get('/api/history').get_json()
        self.assertEqual(resp_b['total'], 1)
        self.assertEqual(len(resp_b['history']['video']), 1)
        self.assertEqual(resp_b['history']['video'][0]['id'], 'vid_rec_b_02')
        self.assertNotIn('alice_video.mp4', str(resp_b))

    # -------------------------------------------------------------------------
    # 7. Dashboard Count Isolation
    # -------------------------------------------------------------------------
    def test_dashboard_count_isolation(self):
        """Dashboard statistics accurately reflect only the authenticated user's counts."""
        user_a = 'active_user'
        user_b = 'idle_user'

        # User A has 3 analyses
        routes_module.record_user_analysis(user_a, 'rec_1', {'media_type': 'image', 'filename': 'f1.jpg', 'predicted_class_id': 0})
        routes_module.record_user_analysis(user_a, 'rec_2', {'media_type': 'image', 'filename': 'f2.jpg', 'predicted_class_id': 1})
        routes_module.record_user_analysis(user_a, 'rec_3', {'media_type': 'video', 'filename': 'f3.mp4', 'predicted_class_id': 2})

        # User A dashboard
        self._register_and_login(user_a)
        dash_a = self.client.get('/dashboard').get_data(as_text=True)
        self.assertIn('id="totalAnalyses">3</div>', dash_a)

        # User B dashboard
        self._register_and_login(user_b)
        dash_b = self.client.get('/dashboard').get_data(as_text=True)
        self.assertIn('id="totalAnalyses">0</div>', dash_b)

    # -------------------------------------------------------------------------
    # 8. History Detail Authorization (IDOR Protection)
    # -------------------------------------------------------------------------
    def test_history_detail_authorization(self):
        """Direct access to another user's record ID must be denied with 403 Forbidden."""
        user_a = 'owner_user'
        user_b = 'intruder_user'

        routes_module.record_user_analysis(user_a, 'sensitive_record_555', {
            'media_type': 'image',
            'filename': 'confidential_medical.jpg',
            'predicted_class_id': 0,
            'predicted_class_label': 'Real',
            'confidence': 0.98
        })

        # Intruder attempts access via API
        self._register_and_login(user_b)
        api_resp = self.client.get('/api/history/sensitive_record_555')
        self.assertEqual(api_resp.status_code, 403)
        api_data = api_resp.get_json()
        self.assertEqual(api_data.get('status'), 'error')
        self.assertIn('Forbidden', api_data.get('error'))

        # Intruder attempts access via page route
        page_resp = self.client.get('/history/sensitive_record_555')
        self.assertEqual(page_resp.status_code, 403)

        # Non-existent record returns 404
        non_existent_resp = self.client.get('/api/history/non_existent_rec_999')
        self.assertEqual(non_existent_resp.status_code, 404)

        # Owner accesses own record -> 200 OK
        self._register_and_login(user_a)
        owner_resp = self.client.get('/api/history/sensitive_record_555')
        self.assertEqual(owner_resp.status_code, 200)
        self.assertEqual(owner_resp.get_json()['record']['id'], 'sensitive_record_555')

    # -------------------------------------------------------------------------
    # 9. Image Media Access Authorization
    # -------------------------------------------------------------------------
    def test_image_media_access_authorization(self):
        """Direct image streaming requests for another user's record must return 403 Forbidden."""
        user_a = 'media_owner_image'
        user_b = 'media_attacker_image'

        # Create dummy image file in test persistent media storage
        img_relpath = 'images/m_alice_test_img.webp'
        abs_img_path = os.path.join(self.test_media_dir, img_relpath)
        os.makedirs(os.path.dirname(abs_img_path), exist_ok=True)
        with open(abs_img_path, 'wb') as f:
            f.write(b'RIFF....WEBPVP8 ...')

        routes_module.record_user_analysis(user_a, 'img_media_rec_001', {
            'media_type': 'image',
            'filename': 'secret_face.webp',
            'media_available': True,
            'storage_relpath': img_relpath,
            'mime_type': 'image/webp'
        })

        # User B attempts to stream User A's image
        self._register_and_login(user_b)
        stream_resp = self.client.get('/api/history/img_media_rec_001/media')
        self.assertEqual(stream_resp.status_code, 403)
        self.assertIn('Forbidden', stream_resp.get_json().get('error'))

        # User A streams own image -> 200 OK
        self._register_and_login(user_a)
        owner_stream = self.client.get('/api/history/img_media_rec_001/media')
        self.assertEqual(owner_stream.status_code, 200)
        owner_stream.close()

    # -------------------------------------------------------------------------
    # 10. Video Media Access Authorization
    # -------------------------------------------------------------------------
    def test_video_media_access_authorization(self):
        """Direct video streaming requests for another user's record must return 403 Forbidden."""
        user_a = 'media_owner_video'
        user_b = 'media_attacker_video'

        vid_relpath = 'videos/m_alice_test_vid.mp4'
        abs_vid_path = os.path.join(self.test_media_dir, vid_relpath)
        os.makedirs(os.path.dirname(abs_vid_path), exist_ok=True)
        with open(abs_vid_path, 'wb') as f:
            f.write(b'\x00\x00\x00\x18ftypmp42....')

        routes_module.record_user_analysis(user_a, 'vid_media_rec_002', {
            'media_type': 'video',
            'filename': 'secret_clip.mp4',
            'media_available': True,
            'storage_relpath': vid_relpath,
            'mime_type': 'video/mp4'
        })

        # User B attempts to stream User A's video
        self._register_and_login(user_b)
        stream_resp = self.client.get('/api/history/vid_media_rec_002/media')
        self.assertEqual(stream_resp.status_code, 403)
        self.assertIn('Forbidden', stream_resp.get_json().get('error'))

        # User A streams own video -> 200 OK
        self._register_and_login(user_a)
        owner_stream = self.client.get('/api/history/vid_media_rec_002/media')
        self.assertEqual(owner_stream.status_code, 200)
        owner_stream.close()

    # -------------------------------------------------------------------------
    # 11. History Deletion Authorization
    # -------------------------------------------------------------------------
    def test_history_deletion_authorization(self):
        """Attempting to delete another user's history record must return 403 Forbidden."""
        user_a = 'delete_target_user'
        user_b = 'delete_attacker_user'

        routes_module.record_user_analysis(user_a, 'rec_to_protect', {
            'media_type': 'image',
            'filename': 'protected_evidence.png',
            'predicted_class_id': 2
        })

        # User B attempts DELETE
        self._register_and_login(user_b)
        del_resp1 = self.client.delete('/api/history/rec_to_protect')
        self.assertEqual(del_resp1.status_code, 403)

        del_resp2 = self.client.post('/api/history/delete/rec_to_protect')
        self.assertEqual(del_resp2.status_code, 403)

        # Verify record was not deleted
        hist = routes_module.load_user_history()
        self.assertEqual(len(hist['users'][user_a]['history']), 1)
        self.assertEqual(hist['users'][user_a]['history'][0]['id'], 'rec_to_protect')

        # User A can delete own record
        self._register_and_login(user_a)
        owner_del = self.client.delete('/api/history/rec_to_protect')
        self.assertEqual(owner_del.status_code, 200)
        self.assertEqual(len(routes_module.load_user_history()['users'][user_a]['history']), 0)

    # -------------------------------------------------------------------------
    # 12. Legacy Praveen History Preservation
    # -------------------------------------------------------------------------
    def test_legacy_praveen_history_preservation(self):
        """Existing legacy history for user 'praveen' is preserved and accessible when praveen logs in."""
        praveen_sample_records = [
            {
                'id': '1794244296704',
                'analysis_id': '1794244296704',
                'filename': 'praveen_test_image.jpg',
                'type': 'image',
                'predicted_class_id': 0,
                'predicted_class_label': 'Real',
                'confidence': 0.945,
                'owner': 'praveen'
            },
            {
                'id': '1794244296705',
                'analysis_id': '1794244296705',
                'filename': 'praveen_test_video.mp4',
                'type': 'video',
                'predicted_class_id': 1,
                'predicted_class_label': 'AI-generated',
                'confidence': 0.882,
                'owner': 'praveen'
            }
        ]
        # Seed user history with praveen's legacy records
        with open(self.test_history_file, 'w', encoding='utf-8') as f:
            json.dump({'users': {'praveen': {'history': praveen_sample_records}}}, f, indent=2)

        # Authenticate as praveen
        self._register_and_login('praveen')

        resp = self.client.get('/api/history')
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data['total'], 2)
        self.assertEqual(len(data['history']['image']), 1)
        self.assertEqual(len(data['history']['video']), 1)
        self.assertEqual(data['history']['image'][0]['filename'], 'praveen_test_image.jpg')
        self.assertEqual(data['history']['video'][0]['filename'], 'praveen_test_video.mp4')

    # -------------------------------------------------------------------------
    # 13. New Users Cannot See Legacy Praveen History
    # -------------------------------------------------------------------------
    def test_new_users_cannot_see_legacy_praveen_history(self):
        """A new user (e.g. test_user_24) must never see praveen's existing history."""
        praveen_records = [
            {
                'id': '1794244296704',
                'analysis_id': '1794244296704',
                'filename': 'praveen_confidential.jpg',
                'type': 'image',
                'predicted_class_id': 0,
                'owner': 'praveen'
            }
        ]
        with open(self.test_history_file, 'w', encoding='utf-8') as f:
            json.dump({'users': {'praveen': {'history': praveen_records}}}, f, indent=2)

        # Register and log in as test_user_24
        self._register_and_login('test_user_24')

        # Check API returns 0 records
        api_data = self.client.get('/api/history').get_json()
        self.assertEqual(api_data['total'], 0)
        self.assertEqual(api_data['history']['image'], [])

        # Check HTML pages do not mention praveen's file
        dash_html = self.client.get('/dashboard').get_data(as_text=True)
        self.assertNotIn('praveen_confidential.jpg', dash_html)
        self.assertIn('id="totalAnalyses">0</div>', dash_html)

        hist_html = self.client.get('/history').get_data(as_text=True)
        self.assertNotIn('praveen_confidential.jpg', hist_html)
        self.assertIn('id="historyTotalCount">0</span>', hist_html)

        # Direct access to praveen's record returns 403 Forbidden
        direct_resp = self.client.get('/api/history/1794244296704')
        self.assertEqual(direct_resp.status_code, 403)

    # -------------------------------------------------------------------------
    # 14. Restart Persistence of Per-User Ownership
    # -------------------------------------------------------------------------
    def test_restart_persistence_of_per_user_ownership(self):
        """User records and ownership persist across application restarts."""
        user_a = 'restart_user_a'
        user_b = 'restart_user_b'

        self._register_and_login(user_a)
        routes_module.record_user_analysis(user_a, 'persist_rec_a', {
            'media_type': 'image',
            'filename': 'persisted_a.png',
            'predicted_class_id': 0
        })

        self._register_and_login(user_b)
        routes_module.record_user_analysis(user_b, 'persist_rec_b', {
            'media_type': 'image',
            'filename': 'persisted_b.png',
            'predicted_class_id': 1
        })

        # Simulate complete application restart by recreating Flask app and client
        new_app = create_app()
        new_app.config['TESTING'] = True
        new_app.config['WTF_CSRF_ENABLED'] = False
        new_client = new_app.test_client()

        # Log into new client as user A
        new_client.post('/login', data={'username': user_a, 'password': 'Password123!'})
        resp_a = new_client.get('/api/history').get_json()
        self.assertEqual(resp_a['total'], 1)
        self.assertEqual(resp_a['history']['image'][0]['id'], 'persist_rec_a')
        self.assertNotIn('persisted_b.png', str(resp_a))

        # Direct access to user B's record across restart returns 403
        idor_resp = new_client.get('/api/history/persist_rec_b')
        self.assertEqual(idor_resp.status_code, 403)

    # -------------------------------------------------------------------------
    # 15. Unassigned Legacy Records Are Not Exposed
    # -------------------------------------------------------------------------
    def test_unassigned_legacy_records_not_exposed(self):
        """Unassigned records without an identifiable owner are not assigned or exposed to normal users."""
        unassigned_data = {
            'users': {},
            'history': [
                {
                    'id': 'unassigned_legacy_001',
                    'analysis_id': 'unassigned_legacy_001',
                    'filename': 'orphan_evidence.png',
                    'type': 'image',
                    'predicted_class_id': 1
                }
            ],
            'unassigned_history': [
                {
                    'id': 'unassigned_legacy_002',
                    'analysis_id': 'unassigned_legacy_002',
                    'filename': 'anonymous_leak.mp4',
                    'type': 'video',
                    'predicted_class_id': 2
                }
            ]
        }
        with open(self.test_history_file, 'w', encoding='utf-8') as f:
            json.dump(unassigned_data, f, indent=2)

        # Authenticate as a normal user
        self._register_and_login('ordinary_user')

        # Check list API does not expose unassigned records
        api_data = self.client.get('/api/history').get_json()
        self.assertEqual(api_data['total'], 0)
        self.assertNotIn('orphan_evidence.png', str(api_data))
        self.assertNotIn('anonymous_leak.mp4', str(api_data))

        # Direct access to unassigned records returns 403 Forbidden
        self.assertEqual(self.client.get('/api/history/unassigned_legacy_001').status_code, 403)
        self.assertEqual(self.client.get('/api/history/unassigned_legacy_002').status_code, 403)
        self.assertEqual(self.client.get('/history/unassigned_legacy_001').status_code, 403)
        self.assertEqual(self.client.get('/api/history/unassigned_legacy_001/media').status_code, 403)
        self.assertEqual(self.client.delete('/api/history/unassigned_legacy_001').status_code, 403)


if __name__ == '__main__':
    unittest.main()
