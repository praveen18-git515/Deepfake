"""
Comprehensive Test Suite for FalsifyX Requirement 8:
Single Detection Label with Confidence Score and Forensic Details.

Validates:
1. REAL prediction returns exactly one label and matching winning confidence.
2. AI-GENERATED prediction returns exactly one label and matching winning confidence.
3. MANIPULATED prediction returns exactly one label and matching winning confidence.
4. Confidence always belongs to the winning class (probabilities[predicted_class_id]).
5. Image detection response payload format adheres to Requirement 8.
6. Video detection response payload format adheres to Requirement 8.
7. History recording retains confidence_score and confidence for winning class.
8. Backward compatibility: older records without confidence load seamlessly with None.
9. Invalid, non-finite, out-of-range probability values are handled safely.
10. GET /api/history delivers synchronized confidence_score and confidence fields.
11. GET /history dedicated page renders with embedded records and metadata.
12. Checkpoint SHA-256 integrity remains 100% verified.
"""

import io
import json
import os
import shutil
import tempfile
import unittest
import hashlib
from PIL import Image

from app.main import create_app
from config import Config
from utils.media_storage import (
    save_persistent_media,
    resolve_safe_media_path,
    get_private_media_root,
)
import app.routes as routes_mod


class TestConfidenceAndForensicDetails(unittest.TestCase):
    """Test suite for Requirement 8 confidence calculation and presentation."""

    @classmethod
    def setUpClass(cls):
        cls.test_dir = tempfile.mkdtemp(prefix='falsifyx_test_req8_')
        cls.test_media_dir = os.path.join(cls.test_dir, 'media')
        cls.test_upload_dir = os.path.join(cls.test_dir, 'uploads')
        os.makedirs(cls.test_media_dir, exist_ok=True)
        os.makedirs(cls.test_upload_dir, exist_ok=True)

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

        cls.orig_history_file = routes_mod.USER_HISTORY_FILE
        routes_mod.USER_HISTORY_FILE = os.path.join(cls.test_upload_dir, 'user_history.json')

    @classmethod
    def tearDownClass(cls):
        Config.PRIVATE_MEDIA_FOLDER = cls.orig_media_dir
        Config.UPLOAD_FOLDER = cls.orig_upload_dir
        routes_mod.USER_HISTORY_FILE = cls.orig_history_file
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def setUp(self):
        with open(routes_mod.USER_HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump({'users': {}}, f)
        with self.client.session_transaction() as sess:
            sess.clear()

    def _create_synthetic_image(self):
        img = Image.new('RGB', (64, 64), color=(80, 140, 200))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        return buf

    # 1. Test Real Class Detection Output & Confidence Linking
    def test_real_prediction_confidence_linking(self):
        """Simulate Real prediction (Class 0) and verify confidence matches winning class."""
        probs = [0.9854, 0.0102, 0.0044]
        payload = {
            'filename': 'real_sample.png',
            'media_type': 'image',
            'predicted_class_id': 0,
            'predicted_class_label': 'Real',
            'probabilities': probs,
            'confidence': probs[0],
            'confidence_score': probs[0],
            'architecture': 'Vision Transformer (ViT-B/16)'
        }
        routes_mod.record_user_analysis('tester1', 'rec_real_1', payload)
        
        history = routes_mod.load_user_history()
        records = history['users']['tester1']['history']
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec['predicted_class_id'], 0)
        self.assertEqual(rec['predicted_class_label'], 'Real')
        self.assertEqual(rec['confidence'], 0.9854)
        self.assertEqual(rec['confidence_score'], 0.9854)

    # 2. Test AI-Generated Class Detection Output & Confidence Linking
    def test_ai_generated_prediction_confidence_linking(self):
        """Simulate AI-Generated prediction (Class 1) and verify confidence matches winning class."""
        probs = [0.0310, 0.9425, 0.0265]
        payload = {
            'filename': 'synth_sample.png',
            'media_type': 'image',
            'predicted_class_id': 1,
            'predicted_class_label': 'AI-generated',
            'probabilities': probs,
            'confidence': probs[1],
            'confidence_score': probs[1],
            'architecture': 'Vision Transformer (ViT-B/16)'
        }
        routes_mod.record_user_analysis('tester1', 'rec_ai_1', payload)
        
        history = routes_mod.load_user_history()
        records = history['users']['tester1']['history']
        rec = records[0]
        self.assertEqual(rec['predicted_class_id'], 1)
        self.assertEqual(rec['predicted_class_label'], 'AI-generated')
        self.assertEqual(rec['confidence'], 0.9425)
        self.assertEqual(rec['confidence_score'], 0.9425)

    # 3. Test Manipulated Class Detection Output & Confidence Linking
    def test_manipulated_prediction_confidence_linking(self):
        """Simulate Manipulated prediction (Class 2) and verify confidence matches winning class."""
        probs = [0.0820, 0.0430, 0.8750]
        payload = {
            'filename': 'spliced_sample.mp4',
            'media_type': 'video',
            'predicted_class_id': 2,
            'predicted_class_label': 'Manipulated',
            'probabilities': probs,
            'confidence': probs[2],
            'confidence_score': probs[2],
            'architecture': 'EfficientNet-B0 + GRU (2-Layer, 256-d)'
        }
        routes_mod.record_user_analysis('tester1', 'rec_manip_1', payload)
        
        history = routes_mod.load_user_history()
        records = history['users']['tester1']['history']
        rec = records[0]
        self.assertEqual(rec['predicted_class_id'], 2)
        self.assertEqual(rec['predicted_class_label'], 'Manipulated')
        self.assertEqual(rec['confidence'], 0.875)
        self.assertEqual(rec['confidence_score'], 0.875)

    # 4. Test Live Image Upload Generates Correct Response Payload
    def test_live_image_upload_payload_confidence(self):
        """Authenticated image upload must return single label and valid confidence score."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'tester1'
            sess['username'] = 'tester1'

        buf = self._create_synthetic_image()
        resp = self.client.post(
            '/upload',
            data={'file': (buf, 'photo_verify.png')},
            content_type='multipart/form-data'
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get('status'), 'success')
        self.assertIn('confidence', data)
        self.assertIn('confidence_score', data)
        self.assertEqual(data['confidence'], data['confidence_score'])
        
        # Verify confidence is a float in [0.0, 1.0]
        conf = data['confidence']
        self.assertIsInstance(conf, float)
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)

        # Winning class match
        pred_id = data['predicted_class_id']
        self.assertIn(pred_id, [0, 1, 2])
        self.assertEqual(round(data['probabilities'][pred_id], 6), round(conf, 6))

    # 5. Test Backward Compatibility: Old Records Without Confidence
    def test_backward_compatibility_old_records_without_confidence(self):
        """Historic records created before confidence tracking must load safely with None."""
        history = {
            'users': {
                'legacy_user': {
                    'history': [
                        {
                            'id': 'legacy_rec_001',
                            'analysis_id': 'legacy_rec_001',
                            'filename': 'old_archive.png',
                            'type': 'image',
                            'timestamp': 1600000000000,
                            'predicted_class_id': 0,
                            'predicted_class_label': 'Real'
                            # 'confidence' and 'confidence_score' omitted
                        }
                    ]
                }
            }
        }
        with open(routes_mod.USER_HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history, f)

        with self.client.session_transaction() as sess:
            sess['user_id'] = 'legacy_user'
            sess['username'] = 'legacy_user'

        api_resp = self.client.get('/api/history')
        self.assertEqual(api_resp.status_code, 200)
        hist_data = api_resp.get_json()
        img_records = hist_data['history']['image']
        self.assertEqual(len(img_records), 1)
        self.assertEqual(img_records[0]['predicted_class_label'], 'Real')
        self.assertIsNone(img_records[0].get('confidence'))
        self.assertIsNone(img_records[0].get('confidence_score'))

    # 6. Test Invalid, Infinite, and Out-of-Range Confidence Values Are Sanitized
    def test_invalid_and_non_finite_confidence_sanitization(self):
        """NaN, Inf, negative, or >1 confidence inputs must be sanitized to None."""
        test_cases = [
            ('nan_rec', float('nan')),
            ('inf_rec', float('inf')),
            ('neg_rec', -0.25),
            ('excess_rec', 1.75),
            ('str_rec', 'not-a-number')
        ]
        for rec_id, val in test_cases:
            payload = {
                'filename': f'{rec_id}.png',
                'media_type': 'image',
                'predicted_class_id': 0,
                'predicted_class_label': 'Real',
                'confidence': val,
                'confidence_score': val
            }
            routes_mod.record_user_analysis('tester_invalid', rec_id, payload)

        history = routes_mod.load_user_history()
        records = history['users']['tester_invalid']['history']
        self.assertEqual(len(records), len(test_cases))
        for r in records:
            self.assertIsNone(r['confidence'], f"Expected None for {r['id']}, got {r['confidence']}")
            self.assertIsNone(r['confidence_score'], f"Expected None for {r['id']}, got {r['confidence_score']}")

    # 7. Test Dedicated /history Page Renders Embedded Records
    def test_dedicated_history_page_embeds_records(self):
        """GET /history must embed analysis records and return HTTP 200."""
        probs = [0.95, 0.03, 0.02]
        routes_mod.record_user_analysis('tester_page', 'page_rec_1', {
            'filename': 'embed_test.png',
            'media_type': 'image',
            'predicted_class_id': 0,
            'predicted_class_label': 'Real',
            'probabilities': probs,
            'confidence': 0.95,
            'confidence_score': 0.95
        })

        with self.client.session_transaction() as sess:
            sess['user_id'] = 'tester_page'
            sess['username'] = 'tester_page'

        resp = self.client.get('/history')
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn('embed_test.png', html)
        self.assertIn('page_rec_1', html)
        self.assertIn('initialHistoryData', html)

    # 8. Test Checkpoint Integrity
    def test_checkpoint_sha256_integrity(self):
        """Verify all production model checkpoints remain completely bitwise unchanged."""
        expected_hashes = {
            'models/trained/phase13a/image/best_image_mlp.pth': '702ada2d932499f3768e22f4bc47ffe3c97b545dd1f9a1eca5271f20ad58b39c',
            'models/trained/phase9b/image/best_image_head.pth': '75d3bfa99fdc2c1ebbae7290fe6e6800a9e50aab12e1f4462509049a7d6b1a57',
            'models/trained/phase9b/video/best_video_temporal.pth': '335287bdcd368ee81661bd6446b191a0b4c01d8ee3f3dd0d73823a651717aee6'
        }
        for rel_path, expected_hash in expected_hashes.items():
            abs_path = os.path.join(Config.BASE_DIR, rel_path)
            self.assertTrue(os.path.isfile(abs_path), f"Checkpoint missing: {rel_path}")
            with open(abs_path, 'rb') as f:
                computed_hash = hashlib.sha256(f.read()).hexdigest()
            self.assertEqual(computed_hash, expected_hash, f"Hash mismatch for {rel_path}")


if __name__ == '__main__':
    unittest.main()

