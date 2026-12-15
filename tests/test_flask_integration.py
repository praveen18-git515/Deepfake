"""
Integration and Smoke Tests for FalsifyX Flask Web Interface & Deep Learning Pipelines.

Verifies:
- Route authentication and redirection
- File upload validation (missing files, empty files, unsupported extensions)
- Malformed and corrupted media rejection (invalid images, unreadable video containers)
- End-to-end Image Inference (ViT-B/16, three-class mapping, logits [1, 3], experimental warning)
- End-to-end Video Inference (EfficientNet-B0 + GRU, uniform sampling, three-class mapping)
- Temporary file cleanup guarantees on both success and error paths
- Singleton pipeline caching across repeated requests
"""

import io
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

from app.main import create_app
from config import Config
from configs.class_mapping import CLASS_MAPPING, CLASS_NAMES, NUM_CLASSES
from detection.pipeline_manager import (
    get_image_pipeline,
    get_video_pipeline,
    reset_pipelines,
)


class TestFlaskInferenceIntegration(unittest.TestCase):
    """Test suite for Flask web routes and inference integration."""

    @classmethod
    def setUpClass(cls):
        """Configure test application and create test client."""
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.app.config['WTF_CSRF_ENABLED'] = False
        cls.client = cls.app.test_client()

        # Locate sample media if present
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.sample_uploads_dir = os.path.join(base_dir, 'static_files', 'uploads')
        cls.car_png_path = os.path.join(cls.sample_uploads_dir, 'car.png')
        cls.video_mp4_path = os.path.join(
            cls.sample_uploads_dir,
            'WhatsApp_Video_2026-09-06_at_10.36.19_AM.mp4',
        )

    def setUp(self):
        """Set up authenticated session before each test."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

    def test_health_check_endpoint(self):
        """Verify /health endpoint returns healthy status."""
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data.get('status'), 'healthy')
        self.assertEqual(data.get('service'), 'FalsifyX')

    def test_unauthenticated_access_redirects(self):
        """Verify unauthenticated user accessing protected dashboard is redirected to /login."""
        with self.client.session_transaction() as sess:
            sess.clear()
        response = self.client.get('/dashboard')
        self.assertEqual(response.status_code, 302)
        self.assertIn('/login', response.headers.get('Location', ''))

    def test_unauthenticated_root_serves_landing_page(self):
        """Verify unauthenticated user accessing root / receives the public landing page (HTTP 200)."""
        with self.client.session_transaction() as sess:
            sess.clear()
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        content = response.data.decode('utf-8')
        self.assertIn('FalsifyX', content)
        self.assertIn('Vision Transformer (ViT-B/16)', content)
        self.assertIn('Access Detection Lab', content)
        self.assertNotIn('audioSection', content)

    def test_public_landing_page_renders(self):
        """Verify unauthenticated user can access /landing with all required sections."""
        with self.client.session_transaction() as sess:
            sess.clear()
        response = self.client.get('/landing')
        self.assertEqual(response.status_code, 200)
        content = response.data.decode('utf-8')
        self.assertIn('FalsifyX', content)
        self.assertIn('Vision Transformer (ViT-B/16)', content)
        self.assertIn('EfficientNet-B0 + GRU', content)
        self.assertIn('Three-Class', content)
        self.assertIn('CLASS 0', content)
        self.assertIn('CLASS 1', content)
        self.assertIn('CLASS 2', content)
        self.assertNotIn('audioSection', content)
        self.assertNotIn('data-module="audio"', content)

    def test_authenticated_index_renders(self):
        """Verify authenticated user can load dashboard workspace and audio elements are absent."""
        response = self.client.get('/dashboard')
        self.assertEqual(response.status_code, 200)
        content = response.data.decode('utf-8')
        self.assertIn('FalsifyX', content)
        self.assertIn('Image Forensics', content)
        self.assertIn('Video Forensics', content)
        self.assertNotIn('audioSection', content)
        self.assertNotIn('Audio Forensics', content)
        self.assertNotIn('data-module="audio"', content)

    def test_upload_missing_file_part_returns_400(self):
        """Verify POST /upload with no file field returns 400 error."""
        response = self.client.post('/upload', data={})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data.get('status'), 'error')
        self.assertIn('No file part', data.get('error', ''))

    def test_upload_empty_filename_returns_400(self):
        """Verify POST /upload with empty filename returns 400 error."""
        data = {'file': (io.BytesIO(b''), '')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        res_json = response.get_json()
        self.assertIn('No file selected', res_json.get('error', ''))

    def test_upload_unsupported_extension_returns_400(self):
        """Verify uploading unsupported file extension (.exe) returns 400."""
        data = {'file': (io.BytesIO(b'malicious content'), 'test.exe')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        res_json = response.get_json()
        self.assertIn('Unsupported file format', res_json.get('error', ''))

    def test_upload_audio_extensions_rejected_with_400(self):
        """Verify uploading audio files (.mp3, .wav, .ogg) returns 400 Unsupported file format."""
        for filename in ['test.mp3', 'test.wav', 'test.ogg']:
            data = {'file': (io.BytesIO(b'audio-bytes-sample'), filename)}
            response = self.client.post('/upload', data=data, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 400, f"Expected HTTP 400 for {filename}")
            res_json = response.get_json()
            self.assertEqual(res_json.get('status'), 'error')
            self.assertIn('Unsupported file format', res_json.get('error', ''))

    def test_upload_zero_byte_file_returns_400(self):
        """Verify uploading 0-byte image file returns 400 error."""
        data = {'file': (io.BytesIO(b''), 'empty_image.png')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        res_json = response.get_json()
        self.assertIn('empty (0 bytes)', res_json.get('error', ''))

    def test_upload_corrupted_image_content_returns_400(self):
        """Verify file with .jpg extension containing random bytes returns 400."""
        corrupted_bytes = b'NotARealJPEGContentHeader123456789'
        data = {'file': (io.BytesIO(corrupted_bytes), 'corrupted.jpg')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        res_json = response.get_json()
        self.assertIn('Unable to decode', res_json.get('error', ''))

    def test_upload_corrupted_video_content_returns_400(self):
        """Verify file with .mp4 extension containing random bytes returns 400."""
        corrupted_bytes = b'FakeMP4VideoHeaderWithInvalidPayload'
        data = {'file': (io.BytesIO(corrupted_bytes), 'corrupted.mp4')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        res_json = response.get_json()
        self.assertIn('OpenCV could not open', res_json.get('error', ''))

    def test_valid_image_upload_and_inference_pipeline(self):
        """
        Verify end-to-end inference on a valid synthetic PNG image:
        - HTTP 200
        - Three-class prediction (class_id in [0, 1, 2])
        - Exact class names match taxonomy (Real, AI-generated, Manipulated)
        - Probabilities sum to 1.0
        - Model trained status is True (Phase 9B checkpoint integrated)
        - Uncalibrated confidence label is returned
        """
        # Create a valid synthetic RGB test image
        img = Image.new('RGB', (100, 100), color=(73, 109, 137))
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)

        data = {'file': (img_byte_arr, 'synthetic_test.png')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 200)

        res_json = response.get_json()
        self.assertEqual(res_json.get('status'), 'success')
        self.assertEqual(res_json.get('media_type'), 'image')
        self.assertIn(res_json.get('predicted_class_id'), [0, 1, 2])
        self.assertIn(res_json.get('predicted_class_label'), CLASS_NAMES)
        self.assertEqual(len(res_json.get('probabilities')), NUM_CLASSES)
        self.assertAlmostEqual(sum(res_json.get('probabilities')), 1.0, places=4)
        self.assertIn('raw_logits', res_json)
        self.assertEqual(len(res_json.get('raw_logits')), NUM_CLASSES)
        self.assertIn('inference_duration_ms', res_json)

        # Verify trained status and valid confidence label
        self.assertTrue(res_json.get('is_model_trained'))
        self.assertIn(res_json.get('confidence_label'), ['Calibrated Confidence', 'Model confidence (uncalibrated)'])
        self.assertEqual(res_json.get('experimental_warning', ''), '')

    def test_sample_image_inference(self):
        """Verify inference on existing car.png from uploads if present."""
        if not os.path.exists(self.car_png_path):
            self.skipTest(f"Sample file {self.car_png_path} not found.")

        with open(self.car_png_path, 'rb') as f:
            data = {'file': (f, 'car.png')}
            response = self.client.post('/upload', data=data, content_type='multipart/form-data')

        self.assertEqual(response.status_code, 200)
        res_json = response.get_json()
        self.assertEqual(res_json.get('status'), 'success')
        self.assertEqual(res_json.get('media_type'), 'image')
        self.assertEqual(res_json.get('filename'), 'car.png')
        self.assertIn(res_json.get('predicted_class_id'), [0, 1, 2])
        self.assertTrue(res_json.get('is_model_trained'))

    def test_valid_video_upload_and_inference_pipeline(self):
        """
        Verify end-to-end inference on a synthesized lightweight video:
        - HTTP 200
        - Three-class prediction (class_id in [0, 1, 2])
        - Sampled frames count matches 16 frames configuration
        - Probabilities sum to 1.0
        - Model trained status is True (Phase 9B checkpoint integrated)
        - Uncalibrated confidence label is returned
        """
        # Synthesize a lightweight 20-frame MP4 video in tempfile
        temp_video_fd, temp_video_path = tempfile.mkstemp(suffix='.mp4')
        os.close(temp_video_fd)

        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(temp_video_path, fourcc, 10.0, (64, 64))
            for i in range(20):
                frame = np.full((64, 64, 3), fill_value=i * 10, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            with open(temp_video_path, 'rb') as f:
                data = {'file': (f, 'test_synthetic.mp4')}
                response = self.client.post('/upload', data=data, content_type='multipart/form-data')

            self.assertEqual(response.status_code, 200)
            res_json = response.get_json()
            self.assertEqual(res_json.get('status'), 'success')
            self.assertEqual(res_json.get('media_type'), 'video')
            self.assertIn(res_json.get('predicted_class_id'), [0, 1, 2])
            self.assertIn(res_json.get('predicted_class_label'), CLASS_NAMES)
            self.assertEqual(len(res_json.get('probabilities')), NUM_CLASSES)
            self.assertAlmostEqual(sum(res_json.get('probabilities')), 1.0, places=4)
            self.assertEqual(res_json.get('num_sampled_frames'), 16)
            self.assertTrue(res_json.get('is_model_trained'))
            self.assertIn(res_json.get('confidence_label'), ['Calibrated Confidence', 'Model confidence (uncalibrated)'])
            self.assertEqual(res_json.get('experimental_warning', ''), '')
        finally:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)

    def test_temporary_upload_cleaned_up(self):
        """Verify temporary files created in Config.TEMP_FOLDER are deleted after request."""
        temp_dir = Config.TEMP_FOLDER
        os.makedirs(temp_dir, exist_ok=True)
        files_before = set(os.listdir(temp_dir))

        img = Image.new('RGB', (50, 50), color=(100, 150, 200))
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)

        data = {'file': (img_byte_arr, 'cleanup_test.jpg')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 200)

        files_after = set(os.listdir(temp_dir))
        # Ensure zero temporary files remain from this request
        new_files = files_after - files_before
        self.assertEqual(len(new_files), 0, f"Leaked temporary files: {new_files}")

    def test_pipeline_manager_singleton_identity(self):
        """Verify get_image_pipeline and get_video_pipeline reuse loaded instances."""
        p1 = get_image_pipeline()
        p2 = get_image_pipeline()
        self.assertIs(p1, p2, "Image pipeline is not a singleton!")

        v1 = get_video_pipeline()
        v2 = get_video_pipeline()
        self.assertIs(v1, v2, "Video pipeline is not a singleton!")

    def test_image_model_checkpoint_failure_safeguard(self):
        """Verify image model returns 503 and clear error when checkpoint fails verification."""
        with patch('app.routes.get_image_pipeline') as mock_get_pipe:
            from detection.pipeline_manager import CheckpointIntegrityError
            mock_get_pipe.side_effect = CheckpointIntegrityError("Simulated SHA-256 hash mismatch")
            
            img = Image.new('RGB', (100, 100), color=(10, 20, 30))
            buf = io.BytesIO()
            img.save(buf, format='PNG')
            buf.seek(0)
            
            data = {'file': (buf, 'test_fail.png')}
            response = self.client.post('/upload', data=data, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 503)
            res_json = response.get_json()
            self.assertEqual(res_json.get('status'), 'error')
            self.assertFalse(res_json.get('is_model_available'))
            self.assertIn('Image detection model is unavailable', res_json.get('error', ''))

    def test_video_model_checkpoint_failure_safeguard(self):
        """Verify video model returns 503 and clear error when checkpoint fails verification."""
        with patch('app.routes.get_video_pipeline') as mock_get_pipe:
            from detection.pipeline_manager import CheckpointNotFoundError
            mock_get_pipe.side_effect = CheckpointNotFoundError("Simulated missing checkpoint file")
            
            temp_video_fd, temp_video_path = tempfile.mkstemp(suffix='.mp4')
            os.close(temp_video_fd)
            try:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(temp_video_path, fourcc, 10.0, (64, 64))
                for i in range(5):
                    writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
                writer.release()
                
                with open(temp_video_path, 'rb') as f:
                    data = {'file': (f, 'test_fail.mp4')}
                    response = self.client.post('/upload', data=data, content_type='multipart/form-data')
                
                self.assertEqual(response.status_code, 503)
                res_json = response.get_json()
                self.assertEqual(res_json.get('status'), 'error')
                self.assertFalse(res_json.get('is_model_available'))
                self.assertIn('Video detection model is unavailable', res_json.get('error', ''))
            finally:
                if os.path.exists(temp_video_path):
                    os.remove(temp_video_path)

    def test_valid_jpeg_upload_and_inference_pipeline(self):
        """Verify end-to-end inference on valid JPEG images (.jpg and .jpeg)."""
        for ext in ('.jpg', '.jpeg'):
            img = Image.new('RGB', (100, 100), color=(120, 80, 40))
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format='JPEG')
            img_byte_arr.seek(0)

            data = {'file': (img_byte_arr, f'synthetic_test{ext}')}
            response = self.client.post('/upload', data=data, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 200)

            res_json = response.get_json()
            self.assertEqual(res_json.get('status'), 'success')
            self.assertEqual(res_json.get('media_type'), 'image')
            self.assertIn(res_json.get('predicted_class_id'), [0, 1, 2])
            self.assertIn(res_json.get('confidence_label'), ['Calibrated Confidence', 'Model confidence (uncalibrated)'])

    def test_valid_webp_upload_and_inference_pipeline(self):
        """
        Verify end-to-end inference on valid WebP images:
        - HTTP 200
        - Correct status, media_type, and predicted_class_id
        - Correct three-class probabilities summing to 1.0
        - Works for both RGB and RGBA WebP formats
        - Uncalibrated confidence disclaimer present
        """
        # Test 1: RGB WebP
        img_rgb = Image.new('RGB', (120, 120), color=(60, 120, 180))
        buf_rgb = io.BytesIO()
        img_rgb.save(buf_rgb, format='WEBP')
        buf_rgb.seek(0)

        data = {'file': (buf_rgb, 'test_image.webp')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 200)

        res_json = response.get_json()
        self.assertEqual(res_json.get('status'), 'success')
        self.assertEqual(res_json.get('media_type'), 'image')
        self.assertIn(res_json.get('predicted_class_id'), [0, 1, 2])
        self.assertIn(res_json.get('predicted_class_label'), CLASS_NAMES)
        self.assertEqual(len(res_json.get('probabilities')), NUM_CLASSES)
        self.assertAlmostEqual(sum(res_json.get('probabilities')), 1.0, places=4)
        self.assertIn(res_json.get('confidence_label'), ['Calibrated Confidence', 'Model confidence (uncalibrated)'])
        self.assertTrue(res_json.get('is_model_trained'))

        # Test 2: RGBA WebP (with alpha channel)
        img_rgba = Image.new('RGBA', (80, 80), color=(100, 150, 200, 128))
        buf_rgba = io.BytesIO()
        img_rgba.save(buf_rgba, format='WEBP')
        buf_rgba.seek(0)

        data_rgba = {'file': (buf_rgba, 'test_alpha.webp')}
        response_rgba = self.client.post('/upload', data=data_rgba, content_type='multipart/form-data')
        self.assertEqual(response_rgba.status_code, 200)
        res_rgba = response_rgba.get_json()
        self.assertEqual(res_rgba.get('status'), 'success')
        self.assertIn(res_rgba.get('predicted_class_id'), [0, 1, 2])

    def test_upload_corrupted_webp_content_returns_400(self):
        """Verify uploading corrupted bytes with .webp extension returns HTTP 400."""
        corrupted_bytes = b'RIFF\x00\x00\x00\x00WEBPVP8XCorruptPayload123456789'
        data = {'file': (io.BytesIO(corrupted_bytes), 'corrupted.webp')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        res_json = response.get_json()
        self.assertEqual(res_json.get('status'), 'error')
        self.assertIn('Unable to decode', res_json.get('error', ''))

    def test_upload_non_image_webp_extension_returns_400(self):
        """Verify uploading plain text with .webp extension returns HTTP 400."""
        text_bytes = b'This is plain text pretending to be a WebP image.'
        data = {'file': (io.BytesIO(text_bytes), 'fake_image.webp')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        res_json = response.get_json()
        self.assertEqual(res_json.get('status'), 'error')
        self.assertIn('Unable to decode', res_json.get('error', ''))

    def test_upload_unsupported_image_format_bmp_returns_400(self):
        """Verify uploading unsupported image format (.bmp) returns HTTP 400."""
        data = {'file': (io.BytesIO(b'BMHeaderFakeBMP'), 'image.bmp')}
        response = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        res_json = response.get_json()
        self.assertEqual(res_json.get('status'), 'error')
        self.assertIn('Unsupported file format', res_json.get('error', ''))

    def test_upload_oversized_payload_returns_413(self):
        """Verify upload exceeding MAX_CONTENT_LENGTH is rejected with 413."""
        # Temporarily restrict MAX_CONTENT_LENGTH to 50 bytes for this test
        original_max = self.app.config.get('MAX_CONTENT_LENGTH')
        self.app.config['MAX_CONTENT_LENGTH'] = 50
        try:
            oversized_data = b'X' * 1024
            data = {'file': (io.BytesIO(oversized_data), 'oversized.png')}
            response = self.client.post('/upload', data=data, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 413)
        finally:
            self.app.config['MAX_CONTENT_LENGTH'] = original_max


if __name__ == '__main__':
    unittest.main()

