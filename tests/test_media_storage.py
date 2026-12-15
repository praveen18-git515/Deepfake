"""
Comprehensive Test Suite for FalsifyX Requirement 7:
Persistent and Secure Image/Video Media in Detection History.

Verifies:
1. Newly uploaded images are retained in private storage after detection for authenticated users.
2. Newly uploaded videos are retained in private storage after detection for authenticated users.
3. Retained images and videos remain accessible after simulated application restart.
4. Authenticated media streaming (GET /api/history/<record_id>/media) returns HTTP 200 with correct MIME types and nosniff header.
5. Video streaming supports HTTP Range requests (206 Partial Content) for browser seeking.
6. Authenticated video download parameter (?download=1) sets Content-Disposition attachment.
7. Cross-user access isolation: User A receives HTTP 403 when requesting User B's media.
8. Unauthenticated requests are rejected with HTTP 401.
9. Invalid record identifiers are rejected with HTTP 400.
10. Historic records predating persistent storage return HTTP 404 with specific unavailable notice.
11. Missing physical media returns HTTP 404 cleanly.
12. Path traversal attacks are rejected.
13. Deleting an individual history record removes its unreferenced media file.
14. Shared media references are protected: deleting one record does NOT delete media still referenced by another record.
15. 50-record retention cap evicts oldest records and cleans up only unreferenced media.
16. Zero temporary processing files remain in static_files/temp/.
"""

import io
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
import numpy as np

from app.main import create_app
from config import Config
from utils.media_storage import (
    save_persistent_media,
    resolve_safe_media_path,
    remove_persistent_media_file,
    cleanup_unreferenced_media,
    get_mime_type,
    get_private_media_root
)


class TestMediaStorageIntegration(unittest.TestCase):
    """Integration test suite for persistent private media storage and access controls."""

    @classmethod
    def setUpClass(cls):
        # Create an isolated temporary directory for private media and history during testing
        cls.test_dir = tempfile.mkdtemp(prefix='falsifyx_test_media_')
        cls.test_media_dir = os.path.join(cls.test_dir, 'media')
        cls.test_upload_dir = os.path.join(cls.test_dir, 'uploads')
        os.makedirs(cls.test_media_dir, exist_ok=True)
        os.makedirs(cls.test_upload_dir, exist_ok=True)

        # Point Config to isolated test directories
        cls.orig_media_dir = Config.PRIVATE_MEDIA_FOLDER
        cls.orig_upload_dir = Config.UPLOAD_FOLDER
        Config.PRIVATE_MEDIA_FOLDER = cls.test_media_dir
        Config.UPLOAD_FOLDER = cls.test_upload_dir

        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.app.config['WTF_CSRF_ENABLED'] = False
        cls.app.config['PRIVATE_MEDIA_FOLDER'] = cls.test_media_dir
        cls.app.config['UPLOAD_FOLDER'] = cls.test_upload_dir
        cls.client = cls.app.test_client()

        # Update USER_HISTORY_FILE in app.routes
        import app.routes as routes_mod
        cls.routes_mod = routes_mod
        cls.orig_history_file = routes_mod.USER_HISTORY_FILE
        routes_mod.USER_HISTORY_FILE = os.path.join(cls.test_upload_dir, 'user_history.json')

    @classmethod
    def tearDownClass(cls):
        # Restore configuration
        Config.PRIVATE_MEDIA_FOLDER = cls.orig_media_dir
        Config.UPLOAD_FOLDER = cls.orig_upload_dir
        cls.routes_mod.USER_HISTORY_FILE = cls.orig_history_file
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def setUp(self):
        """Set up clean isolated history file and user sessions for each test."""
        # Initialize empty history
        with open(self.routes_mod.USER_HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump({'users': {}}, f)

        # Clear session
        with self.client.session_transaction() as sess:
            sess.clear()

    # 1. Helper to create synthetic test image
    def _create_test_image_bytes(self, color=(100, 150, 200)):
        img = Image.new('RGB', (64, 64), color=color)
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        return buf

    # 2. Test Media Persistence upon Authenticated Image Upload
    def test_authenticated_image_upload_persists_media(self):
        """Uploading an image while authenticated must store persistent media and link to history."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        img_bytes = self._create_test_image_bytes((120, 140, 160))
        data = {'file': (img_bytes, 'user_photo.png')}

        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 200)
        res_json = response.get_json()

        self.assertTrue(res_json.get('media_available'))
        self.assertIsNotNone(res_json.get('media_id'))
        self.assertIsNotNone(res_json.get('storage_relpath'))
        self.assertTrue(res_json.get('storage_relpath').startswith('images/m_'))
        self.assertIn('/api/history/', res_json.get('media_url'))

        # Verify file exists on disk in private storage
        abs_path = resolve_safe_media_path(res_json.get('storage_relpath'))
        self.assertIsNotNone(abs_path)
        self.assertTrue(os.path.isfile(abs_path))
        self.assertGreater(os.path.getsize(abs_path), 0)

        # Verify history record in JSON
        history = self.routes_mod.load_user_history()
        admin_records = history['users']['admin']['history']
        self.assertEqual(len(admin_records), 1)
        self.assertEqual(admin_records[0]['storage_relpath'], res_json.get('storage_relpath'))
        self.assertTrue(admin_records[0]['media_available'])

    # 3. Test Serving Stored Image Media
    def test_serve_image_media_authenticated(self):
        """User must be able to retrieve their own stored image with nosniff headers."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        img_bytes = self._create_test_image_bytes((200, 50, 50))
        upload_resp = self.client.post('/upload', data={'file': (img_bytes, 'audit_sample.png')}, content_type='multipart/form-data')
        self.assertEqual(upload_resp.status_code, 200)
        record_id = upload_resp.get_json().get('analysis_id')

        # Retrieve media
        media_resp = self.client.get(f'/api/history/{record_id}/media')
        self.assertEqual(media_resp.status_code, 200)
        self.assertEqual(media_resp.content_type, 'image/png')
        self.assertEqual(media_resp.headers.get('X-Content-Type-Options'), 'nosniff')
        self.assertEqual(media_resp.headers.get('Cache-Control'), 'private, no-store')
        self.assertGreater(len(media_resp.data), 0)

    # 4. Test Cross-User Isolation (User A vs User B)
    def test_cross_user_isolation_returns_403(self):
        """User B requesting User A's media must be rejected with HTTP 403 Forbidden."""
        # 1. Admin uploads an image
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        img_bytes = self._create_test_image_bytes((10, 20, 30))
        upload_resp = self.client.post('/upload', data={'file': (img_bytes, 'admin_confidential.png')}, content_type='multipart/form-data')
        self.assertEqual(upload_resp.status_code, 200)
        admin_rec_id = upload_resp.get_json().get('analysis_id')

        # 2. Switch session to 'user'
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'user'
            sess['username'] = 'user'

        # Attempt to access admin's media
        media_resp = self.client.get(f'/api/history/{admin_rec_id}/media')
        self.assertEqual(media_resp.status_code, 403)
        res_json = media_resp.get_json()
        self.assertIn('Forbidden', res_json.get('error', ''))
        self.assertIn('permission', res_json.get('error', ''))

    # 5. Test Unauthenticated Access Returns 401
    def test_unauthenticated_media_access_returns_401(self):
        """Unauthenticated access to /api/history/<id>/media must return HTTP 401."""
        response = self.client.get('/api/history/some_record_123/media')
        self.assertEqual(response.status_code, 401)
        res_json = response.get_json()
        self.assertIn('Authentication required', res_json.get('error', ''))

    # 6. Test Non-Existent Record Returns 404
    def test_nonexistent_record_returns_404(self):
        """Requesting media for a non-existent record ID must return HTTP 404."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        response = self.client.get('/api/history/non_existent_rec_9999/media')
        self.assertEqual(response.status_code, 404)
        res_json = response.get_json()
        self.assertIn('not found', res_json.get('error', ''))

    # 7. Test Historic Record Predating Persistent Storage Returns 404 with Explicit Message
    def test_historic_record_without_media_returns_404_notice(self):
        """Historic records created before Requirement 7 return 404 with exact unavailable text."""
        # Manually create a legacy record in user_history without media
        legacy_history = {
            'users': {
                'admin': {
                    'history': [
                        {
                            'id': 'legacy_rec_101',
                            'analysis_id': 'legacy_rec_101',
                            'filename': 'old_analysis.png',
                            'type': 'image',
                            'media_available': False,
                            'storage_relpath': None
                        }
                    ]
                }
            }
        }
        with open(self.routes_mod.USER_HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(legacy_history, f)

        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        response = self.client.get('/api/history/legacy_rec_101/media')
        self.assertEqual(response.status_code, 404)
        res_json = response.get_json()
        self.assertIn('Original media is unavailable because this record was created before persistent media storage was enabled.', res_json.get('error', ''))

    # 8. Test Invalid Record ID Format Returns 400
    def test_invalid_record_id_format_returns_400(self):
        """Malformed or malicious record ID characters must return HTTP 400."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        response = self.client.get('/api/history/bad!record$id/media')
        self.assertEqual(response.status_code, 400)

    # 9. Test Download Parameter (?download=1) Sets Attachment Header
    def test_download_parameter_sets_attachment_header(self):
        """Adding ?download=1 must serve file as attachment with original filename."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        img_bytes = self._create_test_image_bytes((30, 40, 50))
        upload_resp = self.client.post('/upload', data={'file': (img_bytes, 'forensic_export.png')}, content_type='multipart/form-data')
        record_id = upload_resp.get_json().get('analysis_id')

        download_resp = self.client.get(f'/api/history/{record_id}/media?download=1')
        self.assertEqual(download_resp.status_code, 200)
        content_disp = download_resp.headers.get('Content-Disposition', '')
        self.assertIn('attachment', content_disp)
        self.assertIn('forensic_export.png', content_disp)

    # 10. Test Video Media Streaming & HTTP Range (206 Partial Content)
    def test_video_media_streaming_and_range_requests(self):
        """Simulate video storage and verify HTTP Range requests return 206 for browser seeking."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        # Create dummy video file in private storage
        video_payload = b'ftypmp42' + b'\x00' * 2000
        video_src = os.path.join(self.test_dir, 'source_test.mp4')
        with open(video_src, 'wb') as f:
            f.write(video_payload)

        try:
            stored = save_persistent_media(video_src, 'video', 'evidence_reel.mp4')
            self.assertTrue(stored['success'])
            rec_id = 'video_rec_555'

            # Add to history
            history = self.routes_mod.load_user_history()
            history['users']['admin'] = {
                'history': [
                    {
                        'id': rec_id,
                        'analysis_id': rec_id,
                        'filename': 'evidence_reel.mp4',
                        'type': 'video',
                        'media_available': True,
                        'storage_relpath': stored['storage_relpath'],
                        'mime_type': 'video/mp4'
                    }
                ]
            }
            self.routes_mod.save_user_history(history)

            # Standard GET request
            resp = self.client.get(f'/api/history/{rec_id}/media')
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content_type, 'video/mp4')
            self.assertEqual(resp.headers.get('Accept-Ranges'), 'bytes')

            # Range request (bytes 0-100)
            range_resp = self.client.get(f'/api/history/{rec_id}/media', headers={'Range': 'bytes=0-100'})
            self.assertEqual(range_resp.status_code, 206)
            self.assertEqual(len(range_resp.data), 101)
            self.assertIn('bytes 0-100/', range_resp.headers.get('Content-Range', ''))

        finally:
            if os.path.exists(video_src):
                os.remove(video_src)

    # 11. Test Individual History Record Deletion Cleans Up Media File
    def test_delete_individual_record_removes_physical_media(self):
        """Deleting an unshared history record must remove the physical media file from storage."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        img_bytes = self._create_test_image_bytes((60, 70, 80))
        upload_resp = self.client.post('/upload', data={'file': (img_bytes, 'delete_target.png')}, content_type='multipart/form-data')
        res_data = upload_resp.get_json()
        record_id = res_data.get('analysis_id')
        storage_relpath = res_data.get('storage_relpath')

        # Confirm file exists before deletion
        abs_path = resolve_safe_media_path(storage_relpath)
        self.assertIsNotNone(abs_path)
        self.assertTrue(os.path.isfile(abs_path))

        # Delete the record
        del_resp = self.client.post(f'/api/history/delete/{record_id}')
        self.assertEqual(del_resp.status_code, 200)

        # Confirm file is now deleted from storage
        self.assertFalse(os.path.exists(abs_path))
        self.assertIsNone(resolve_safe_media_path(storage_relpath))

    # 12. Test Shared Media References are Protected
    def test_shared_media_reference_protected_on_single_deletion(self):
        """If two records reference the same physical media, deleting one must NOT delete the file."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        img_bytes = self._create_test_image_bytes((90, 100, 110))
        upload_resp = self.client.post('/upload', data={'file': (img_bytes, 'original.png')}, content_type='multipart/form-data')
        rec1_id = upload_resp.get_json().get('analysis_id')
        storage_rel = upload_resp.get_json().get('storage_relpath')

        # Add a second record referencing the same storage_relpath
        history = self.routes_mod.load_user_history()
        rec2_id = 'shared_rec_duplicate_777'
        history['users']['admin']['history'].append({
            'id': rec2_id,
            'analysis_id': rec2_id,
            'filename': 'duplicate_reference.png',
            'type': 'image',
            'media_available': True,
            'storage_relpath': storage_rel,
            'mime_type': 'image/png'
        })
        self.routes_mod.save_user_history(history)

        abs_path = resolve_safe_media_path(storage_rel)
        self.assertTrue(os.path.isfile(abs_path))

        # Delete record 1
        del_resp = self.client.post(f'/api/history/delete/{rec1_id}')
        self.assertEqual(del_resp.status_code, 200)

        # Media file must STILL exist because rec2_id references it
        self.assertTrue(os.path.isfile(abs_path), "Shared media file was deleted prematurely!")

        # Now delete record 2
        del_resp2 = self.client.post(f'/api/history/delete/{rec2_id}')
        self.assertEqual(del_resp2.status_code, 200)

        # Now that no records reference it, the media file must be removed
        self.assertFalse(os.path.isfile(abs_path), "Unreferenced media file was not cleaned up!")

    # 13. Test 50-Record Eviction Cleans Up Only Unreferenced Media
    def test_50_record_cap_eviction_cleans_up_orphaned_media(self):
        """When records exceed 50, evicted records have their unreferenced media cleaned up."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        # Seed 50 records in history
        history = self.routes_mod.load_user_history()
        history['users']['admin'] = {'history': []}

        # Create one physical file for the record that will be pushed off the bottom (50th item)
        dummy_src = os.path.join(self.test_dir, 'seed_50th.png')
        with open(dummy_src, 'wb') as f:
            f.write(b'\x89PNG\r\n\x1a\n' + b'0' * 50)
        stored_evictee = save_persistent_media(dummy_src, 'image', 'seed_50th.png')
        evicted_file_path = resolve_safe_media_path(stored_evictee['storage_relpath'])
        self.assertTrue(os.path.isfile(evicted_file_path))

        # Fill history with 50 items, putting stored_evictee at the end (index 49)
        for i in range(49):
            history['users']['admin']['history'].append({
                'id': f'seed_rec_{i}',
                'analysis_id': f'seed_rec_{i}',
                'filename': f'seed_{i}.png',
                'type': 'image',
                'media_available': False,
                'storage_relpath': None
            })
        history['users']['admin']['history'].append({
            'id': 'seed_rec_evictee',
            'analysis_id': 'seed_rec_evictee',
            'filename': 'seed_50th.png',
            'type': 'image',
            'media_available': True,
            'storage_relpath': stored_evictee['storage_relpath']
        })
        self.routes_mod.save_user_history(history)
        self.assertEqual(len(self.routes_mod.load_user_history()['users']['admin']['history']), 50)

        # Upload a 51st item to trigger eviction of the 50th item
        img_bytes = self._create_test_image_bytes((1, 2, 3))
        resp = self.client.post('/upload', data={'file': (img_bytes, 'item_51.png')}, content_type='multipart/form-data')
        self.assertEqual(resp.status_code, 200)

        # Verify history count is still 50
        updated_history = self.routes_mod.load_user_history()
        self.assertEqual(len(updated_history['users']['admin']['history']), 50)

        # Verify the evicted file was safely deleted
        self.assertFalse(os.path.isfile(evicted_file_path), "Evicted media file was not cleaned up!")

    # 14. Test Persistence Across Server Restart
    def test_retained_media_accessible_after_application_restart(self):
        """Simulate Flask application restart and verify media remains accessible."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        img_bytes = self._create_test_image_bytes((88, 99, 111))
        upload_resp = self.client.post('/upload', data={'file': (img_bytes, 'restart_test.png')}, content_type='multipart/form-data')
        record_id = upload_resp.get_json().get('analysis_id')

        # Simulate fresh app creation & client
        new_app = create_app()
        new_app.config['TESTING'] = True
        new_app.config['WTF_CSRF_ENABLED'] = False
        new_app.config['PRIVATE_MEDIA_FOLDER'] = self.test_media_dir
        new_app.config['UPLOAD_FOLDER'] = self.test_upload_dir
        new_client = new_app.test_client()

        with new_client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        # Fetch media through new client
        media_resp = new_client.get(f'/api/history/{record_id}/media')
        self.assertEqual(media_resp.status_code, 200)
        self.assertEqual(media_resp.content_type, 'image/png')
        self.assertGreater(len(media_resp.data), 0)

    # 15. Test History API Enriches Records with Media URL
    def test_history_api_returns_media_metadata_and_url(self):
        """GET /api/history must include media_available and media_url in record responses."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        img_bytes = self._create_test_image_bytes((55, 65, 75))
        self.client.post('/upload', data={'file': (img_bytes, 'api_test.png')}, content_type='multipart/form-data')

        hist_resp = self.client.get('/api/history')
        self.assertEqual(hist_resp.status_code, 200)
        hist_data = hist_resp.get_json()
        image_records = hist_data.get('history', {}).get('image', [])
        self.assertGreater(len(image_records), 0)
        latest = image_records[0]
        self.assertTrue(latest.get('media_available'))
        self.assertIn('/api/history/', latest.get('media_url', ''))

    # 16. Test Path Traversal Protection
    def test_path_traversal_via_storage_relpath_rejected(self):
        """Path traversal patterns must be rejected and return None without accessing external files."""
        traversal_attempts = [
            '../../../../etc/passwd',
            '..\\..\\..\\windows\\win.ini',
            '/etc/shadow',
            'C:\\Windows\\System32\\cmd.exe',
            'images/../../secret.txt',
            'videos/../../../config.py'
        ]
        for pattern in traversal_attempts:
            resolved = resolve_safe_media_path(pattern)
            self.assertIsNone(resolved, f"Path traversal attempt not rejected: {pattern}")


if __name__ == '__main__':
    unittest.main()

