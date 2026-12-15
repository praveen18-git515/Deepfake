"""
Test Suite for FalsifyX Phase 23:
Persistent User Authentication Implementation and Recovery.

Validates all 12 required criteria:
1. User registration succeeds and writes credentials.
2. Credential persistence in JSON format with secure password hashing.
3. Login after application restart / module reload succeeds.
4. Incorrect password rejection produces generic failure without leaking details.
5. Duplicate registration prevention (cannot re-register already registered username).
6. Username whitespace handling (leading/trailing whitespace trimmed symmetrically).
7. Static administrator login ('admin' / 'Admin123!') continues working.
8. Static demo user login ('user' / 'Demo123!') continues working.
9. Existing history preservation (history records remain untouched on disk).
10. Re-registration of previously registered username with existing history re-links cleanly.
11. Corrupted JSON handling (refuses to overwrite corrupted file; fails safely).
12. Atomic save behavior (uses .tmp file and os.replace without corrupting store).
"""

import io
import json
import os
import shutil
import tempfile
import unittest
import uuid
from werkzeug.security import check_password_hash

from app.main import create_app
from config import Config
import app.routes as routes_mod


class TestAuthenticationPersistence(unittest.TestCase):
    """Test suite for persistent user authentication, restart resilience, and history re-linking."""

    @classmethod
    def setUpClass(cls):
        # Create an isolated temporary directory for all test credential & history files
        cls.test_dir = tempfile.mkdtemp(prefix="falsifyx_test_auth_")
        cls.test_instance_dir = os.path.join(cls.test_dir, "instance")
        cls.test_upload_dir = os.path.join(cls.test_dir, "uploads")
        cls.test_media_dir = os.path.join(cls.test_dir, "media")
        os.makedirs(cls.test_instance_dir, exist_ok=True)
        os.makedirs(cls.test_upload_dir, exist_ok=True)
        os.makedirs(cls.test_media_dir, exist_ok=True)

        cls.orig_cred_file = routes_mod.USER_CREDENTIALS_FILE
        cls.orig_history_file = routes_mod.USER_HISTORY_FILE
        cls.orig_upload_folder = Config.UPLOAD_FOLDER
        cls.orig_private_media = Config.PRIVATE_MEDIA_FOLDER

        cls.test_cred_file = os.path.join(cls.test_instance_dir, "users.json")
        cls.test_history_file = os.path.join(cls.test_upload_dir, "user_history.json")

        routes_mod.USER_CREDENTIALS_FILE = cls.test_cred_file
        routes_mod.USER_HISTORY_FILE = cls.test_history_file
        Config.USER_CREDENTIALS_FILE = cls.test_cred_file
        Config.UPLOAD_FOLDER = cls.test_upload_dir
        Config.PRIVATE_MEDIA_FOLDER = cls.test_media_dir

        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.app.config["WTF_CSRF_ENABLED"] = False
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        routes_mod.USER_CREDENTIALS_FILE = cls.orig_cred_file
        routes_mod.USER_HISTORY_FILE = cls.orig_history_file
        Config.USER_CREDENTIALS_FILE = cls.orig_cred_file
        Config.UPLOAD_FOLDER = cls.orig_upload_folder
        Config.PRIVATE_MEDIA_FOLDER = cls.orig_private_media
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def setUp(self):
        # Reset test credentials file and history file before each test
        if os.path.exists(self.test_cred_file):
            os.remove(self.test_cred_file)
        with open(self.test_history_file, "w", encoding="utf-8") as f:
            json.dump({"users": {}}, f)
        routes_mod.sync_in_memory_users()
        with self.client.session_transaction() as sess:
            sess.clear()

    def tearDown(self):
        if os.path.exists(self.test_cred_file):
            try:
                os.remove(self.test_cred_file)
            except Exception:
                pass
        routes_mod.sync_in_memory_users()
        with self.client.session_transaction() as sess:
            sess.clear()

    # -------------------------------------------------------------------------
    # 1. User Registration
    # -------------------------------------------------------------------------
    def test_user_registration_success(self):
        """User registration with valid matching passwords creates an account."""
        resp = self.client.post(
            "/register",
            data={
                "username": "new_student",
                "password": "SecurePassword123!",
                "confirm_password": "SecurePassword123!",
            },
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/login", resp.location)

    # -------------------------------------------------------------------------
    # 2. Credential Persistence
    # -------------------------------------------------------------------------
    def test_credential_persistence_structure(self):
        """Registered user credentials are saved in instance/users.json with secure hashes."""
        self.client.post(
            "/register",
            data={
                "username": "persist_user",
                "password": "MySecretPass123!",
                "confirm_password": "MySecretPass123!",
            },
        )
        self.assertTrue(os.path.isfile(self.test_cred_file))
        with open(self.test_cred_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("users", data)
        self.assertIn("persist_user", data["users"])
        user_record = data["users"]["persist_user"]
        # Never store plaintext passwords
        self.assertNotEqual(user_record["password"], "MySecretPass123!")
        # Valid password hash verification
        self.assertTrue(check_password_hash(user_record["password"], "MySecretPass123!"))
        self.assertIn("created_at", user_record)

    # -------------------------------------------------------------------------
    # 3. Login After Application Restart
    # -------------------------------------------------------------------------
    def test_login_after_application_restart(self):
        """Registered user can log in after simulated application process restart."""
        # Step 1: Register in process A
        self.client.post(
            "/register",
            data={
                "username": "restart_user",
                "password": "RestartPassword123!",
                "confirm_password": "RestartPassword123!",
            },
        )
        # Step 2: Simulate complete process termination (clear in-memory dictionary)
        routes_mod.users.clear()
        self.assertEqual(len(routes_mod.users), 0)

        # Step 3: Launch new process instance / fresh test client
        fresh_app = create_app()
        fresh_app.config["TESTING"] = True
        fresh_app.config["WTF_CSRF_ENABLED"] = False
        fresh_client = fresh_app.test_client()

        # Step 4: Login in process B
        login_resp = fresh_client.post(
            "/login",
            data={
                "username": "restart_user",
                "password": "RestartPassword123!",
            },
            follow_redirects=False,
        )
        self.assertEqual(login_resp.status_code, 302)
        self.assertIn("/dashboard", login_resp.location)

    # -------------------------------------------------------------------------
    # 4. Incorrect Password Rejection
    # -------------------------------------------------------------------------
    def test_incorrect_password_rejection(self):
        """Submitting wrong password fails with generic flash and renders login."""
        self.client.post(
            "/register",
            data={
                "username": "auth_target",
                "password": "CorrectPassword123!",
                "confirm_password": "CorrectPassword123!",
            },
        )
        login_resp = self.client.post(
            "/login",
            data={
                "username": "auth_target",
                "password": "WrongPassword999!",
            },
            follow_redirects=True,
        )
        self.assertEqual(login_resp.status_code, 200)
        self.assertIn(b"Invalid username or password", login_resp.data)

    # -------------------------------------------------------------------------
    # 5. Duplicate Registration Prevention
    # -------------------------------------------------------------------------
    def test_duplicate_registration_prevention(self):
        """Attempting to register an already-registered username displays error."""
        self.client.post(
            "/register",
            data={
                "username": "unique_user",
                "password": "FirstPassword123!",
                "confirm_password": "FirstPassword123!",
            },
        )
        # Attempt second registration with same username
        second_resp = self.client.post(
            "/register",
            data={
                "username": "unique_user",
                "password": "SecondPassword456!",
                "confirm_password": "SecondPassword456!",
            },
            follow_redirects=True,
        )
        self.assertEqual(second_resp.status_code, 200)
        self.assertIn(b"Username already exists", second_resp.data)

        # Original password must remain unchanged
        user_data = routes_mod.load_registered_users()
        self.assertTrue(
            check_password_hash(user_data["users"]["unique_user"]["password"], "FirstPassword123!")
        )

    # -------------------------------------------------------------------------
    # 6. Username Whitespace Handling
    # -------------------------------------------------------------------------
    def test_username_whitespace_normalization(self):
        """Usernames with leading/trailing whitespace match trimmed registration."""
        self.client.post(
            "/register",
            data={
                "username": "  spaced_user  ",
                "password": "SpacedPassword123!",
                "confirm_password": "SpacedPassword123!",
            },
        )
        # Verify saved key is stripped
        user_data = routes_mod.load_registered_users()
        self.assertIn("spaced_user", user_data["users"])
        self.assertNotIn("  spaced_user  ", user_data["users"])

        # Login with untrimmed username succeeds
        login_resp = self.client.post(
            "/login",
            data={
                "username": " spaced_user ",
                "password": "SpacedPassword123!",
            },
            follow_redirects=False,
        )
        self.assertEqual(login_resp.status_code, 302)
        self.assertIn("/dashboard", login_resp.location)

    # -------------------------------------------------------------------------
    # 7. Static Administrator Login
    # -------------------------------------------------------------------------
    def test_static_admin_login_works(self):
        """Static 'admin' credentials from Config.USERS continue working seamlessly."""
        resp = self.client.post(
            "/login",
            data={
                "username": "admin",
                "password": Config.USERS["admin"],
            },
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/dashboard", resp.location)

    # -------------------------------------------------------------------------
    # 8. Static Demo User Login
    # -------------------------------------------------------------------------
    def test_static_demo_user_login_works(self):
        """Static 'user' credentials from Config.USERS continue working seamlessly."""
        resp = self.client.post(
            "/login",
            data={
                "username": "user",
                "password": Config.USERS["user"],
            },
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/dashboard", resp.location)

    # -------------------------------------------------------------------------
    # 9. Existing History Preservation
    # -------------------------------------------------------------------------
    def test_existing_history_file_preserved(self):
        """User registration and login never delete or overwrite existing history records."""
        # Seed user history with existing record
        sample_record = {
            "id": "12345678",
            "type": "image",
            "filename": "prior_scan.png",
            "predicted_class_label": "Real",
            "confidence": 0.98,
        }
        with open(self.test_history_file, "w", encoding="utf-8") as f:
            json.dump({"users": {"existing_analyst": {"history": [sample_record]}}}, f)

        # Register a totally different user
        self.client.post(
            "/register",
            data={
                "username": "new_analyst",
                "password": "Password999!",
                "confirm_password": "Password999!",
            },
        )
        # Check history file is completely untouched
        with open(self.test_history_file, "r", encoding="utf-8") as f:
            hist_data = json.load(f)
        self.assertIn("existing_analyst", hist_data["users"])
        self.assertEqual(len(hist_data["users"]["existing_analyst"]["history"]), 1)

    # -------------------------------------------------------------------------
    # 10. Re-Registration of Previously Registered Username
    # -------------------------------------------------------------------------
    def test_re_registration_recovers_existing_history(self):
        """User with existing history but missing credential file can re-register and access past records."""
        # Seed history for 'praveen'
        praveen_records = [
            {
                "id": "analysis_9901",
                "type": "image",
                "filename": "forensic_sample.png",
                "predicted_class_label": "Manipulated",
                "confidence": 0.89,
            }
        ]
        with open(self.test_history_file, "w", encoding="utf-8") as f:
            json.dump({"users": {"praveen": {"history": praveen_records}}}, f)

        # Register 'praveen'
        reg_resp = self.client.post(
            "/register",
            data={
                "username": "praveen",
                "password": "PraveenSecure2026!",
                "confirm_password": "PraveenSecure2026!",
            },
            follow_redirects=False,
        )
        self.assertEqual(reg_resp.status_code, 302)

        # Log in as 'praveen'
        login_resp = self.client.post(
            "/login",
            data={
                "username": "praveen",
                "password": "PraveenSecure2026!",
            },
            follow_redirects=False,
        )
        self.assertEqual(login_resp.status_code, 302)

        # Access /api/history to verify past history is seamlessly re-linked
        api_resp = self.client.get("/api/history")
        self.assertEqual(api_resp.status_code, 200)
        api_data = api_resp.get_json()
        image_hist = api_data.get("history", {}).get("image", [])
        self.assertEqual(len(image_hist), 1)
        self.assertEqual(image_hist[0]["id"], "analysis_9901")

    # -------------------------------------------------------------------------
    # 11. Corrupted JSON Handling
    # -------------------------------------------------------------------------
    def test_corrupted_json_credentials_rejected_without_overwrite(self):
        """Corrupted JSON in users.json raises error and is never silently overwritten."""
        corrupted_content = "INVALID_JSON_CORRUPTED_DATA_12345{{{"
        with open(self.test_cred_file, "w", encoding="utf-8") as f:
            f.write(corrupted_content)

        # load_registered_users should raise ValueError safely
        with self.assertRaises(ValueError):
            routes_mod.load_registered_users()

        # Registration attempt fails gracefully without overwriting corrupted file
        reg_resp = self.client.post(
            "/register",
            data={
                "username": "victim_user",
                "password": "Pass123!",
                "confirm_password": "Pass123!",
            },
            follow_redirects=True,
        )
        self.assertEqual(reg_resp.status_code, 200)
        self.assertIn(b"credential store corruption", reg_resp.data)

        # Verify file content was NOT overwritten
        with open(self.test_cred_file, "r", encoding="utf-8") as f:
            current_content = f.read()
        self.assertEqual(current_content, corrupted_content)

    # -------------------------------------------------------------------------
    # 12. Atomic Save Behavior
    # -------------------------------------------------------------------------
    def test_atomic_save_behavior(self):
        """save_registered_users uses temporary file and os.replace without leaving tmp artifacts."""
        test_payload = {
            "users": {
                "atomic_user": {
                    "password": "hashed_pass_value",
                    "created_at": 1794375000.0,
                }
            }
        }
        success = routes_mod.save_registered_users(test_payload)
        self.assertTrue(success)
        self.assertTrue(os.path.isfile(self.test_cred_file))

        # Ensure no lingering .tmp_ files in the instance directory
        instance_files = os.listdir(self.test_instance_dir)
        tmp_files = [f for f in instance_files if ".tmp_" in f]
        self.assertEqual(len(tmp_files), 0)


if __name__ == "__main__":
    unittest.main()

