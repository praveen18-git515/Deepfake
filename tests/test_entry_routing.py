"""
Unit and Integration Tests for FalsifyX Requirement 6: Default Entry Point Routing.

Verifies:
1. Opening root '/' serves the public landing page (HTTP 200) for unauthenticated visitors.
2. Opening '/landing' also serves the landing page (HTTP 200).
3. Accessing protected '/dashboard' without session redirects to '/login?next=%2Fdashboard'.
4. Accessing protected '/index' alias without session redirects to '/login?next=%2Findex'.
5. Accessing protected '/history' without session redirects to '/login?next=%2Fhistory'.
6. Authenticated user visiting '/' sees landing page with user badge and 'Enter Detection Lab' CTA.
7. Authenticated user visiting '/dashboard' directly accesses detection workspace (HTTP 200).
8. Authenticated user visiting '/index' directly accesses detection workspace (HTTP 200).
9. Login page preserves 'next' parameter in hidden input field.
10. Successful login with 'next' parameter redirects directly to the target destination.
11. Successful login without 'next' parameter defaults to '/dashboard'.
12. Open redirect attacks (absolute URLs, protocol-relative '//') are rejected, defaulting safely to '/dashboard'.
13. Already authenticated user visiting '/login' is redirected directly to '/dashboard'.
14. Logout clears session and redirects to public landing page ('/').
"""

import unittest
from app.main import create_app
from config import Config


class TestEntryRouting(unittest.TestCase):
    """Test suite verifying public landing page default entry and login redirection behaviors."""

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.app.config['WTF_CSRF_ENABLED'] = False
        cls.client = cls.app.test_client()

    def setUp(self):
        """Ensure clean unauthenticated session for each test."""
        with self.client.session_transaction() as sess:
            sess.clear()

    # 1. Unauthenticated Root Entry
    def test_unauthenticated_root_serves_landing_page(self):
        """Visiting root '/' must return HTTP 200 with landing page content, not redirect to /login."""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        content = response.data.decode('utf-8')
        self.assertIn('Defending Digital Authenticity', content)
        self.assertIn('Access Detection Lab', content)
        self.assertIn('Sign In', content)
        self.assertNotIn('audioSection', content)

    # 2. Public Landing Alias
    def test_unauthenticated_landing_alias_serves_landing_page(self):
        """Visiting '/landing' must return HTTP 200 with landing page content."""
        response = self.client.get('/landing')
        self.assertEqual(response.status_code, 200)
        content = response.data.decode('utf-8')
        self.assertIn('Defending Digital Authenticity', content)
        self.assertIn('Vision Transformer (ViT-B/16)', content)

    # 3. Protected Dashboard Redirection
    def test_unauthenticated_dashboard_redirects_with_next(self):
        """Unauthenticated access to '/dashboard' must redirect to '/login?next=/dashboard'."""
        response = self.client.get('/dashboard')
        self.assertEqual(response.status_code, 302)
        location = response.headers.get('Location', '')
        self.assertIn('/login', location)
        self.assertTrue('next=/dashboard' in location or 'next=%2Fdashboard' in location)

    # 4. Protected Index Alias Redirection
    def test_unauthenticated_index_alias_redirects_with_next(self):
        """Unauthenticated access to '/index' must redirect to '/login?next=/index'."""
        response = self.client.get('/index')
        self.assertEqual(response.status_code, 302)
        location = response.headers.get('Location', '')
        self.assertIn('/login', location)
        self.assertTrue('next=/index' in location or 'next=%2Findex' in location)

    # 5. Protected History Redirection
    def test_unauthenticated_history_redirects_with_next(self):
        """Unauthenticated access to '/history' must redirect to '/login?next=/history'."""
        response = self.client.get('/history')
        self.assertEqual(response.status_code, 302)
        location = response.headers.get('Location', '')
        self.assertIn('/login', location)
        self.assertTrue('next=/history' in location or 'next=%2Fhistory' in location)

    # 6. Authenticated Root Access
    def test_authenticated_root_displays_user_context(self):
        """Authenticated user visiting '/' must see landing page with user badge and 'Enter Detection Lab' CTA."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        content = response.data.decode('utf-8')
        self.assertIn('admin', content)
        self.assertIn('Enter Detection Lab', content)
        self.assertIn('Sign Out', content)

    # 7. Authenticated Dashboard Access
    def test_authenticated_dashboard_renders_workspace(self):
        """Authenticated user visiting '/dashboard' must receive detection workspace (HTTP 200)."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        response = self.client.get('/dashboard')
        self.assertEqual(response.status_code, 200)
        content = response.data.decode('utf-8')
        self.assertIn('Media Authentication Workspace', content)
        self.assertIn('Image Forensics', content)
        self.assertIn('Video Forensics', content)

    # 8. Authenticated Index Access (Backward Compatibility)
    def test_authenticated_index_renders_workspace(self):
        """Authenticated user visiting '/index' must receive detection workspace (HTTP 200)."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        response = self.client.get('/index')
        self.assertEqual(response.status_code, 200)
        content = response.data.decode('utf-8')
        self.assertIn('Media Authentication Workspace', content)

    # 9. Login Page Preserves Next Parameter
    def test_login_page_renders_hidden_next_field(self):
        """GET '/login?next=/dashboard' must render hidden input field preserving next parameter."""
        response = self.client.get('/login?next=/dashboard')
        self.assertEqual(response.status_code, 200)
        content = response.data.decode('utf-8')
        self.assertIn('name="next"', content)
        self.assertIn('value="/dashboard"', content)

    # 10. Login Success Redirects to Next
    def test_login_success_redirects_to_next_target(self):
        """Successful login with next=/dashboard must redirect directly to /dashboard."""
        response = self.client.post('/login?next=/dashboard', data={
            'username': 'admin',
            'password': Config.USERS['admin']
        })
        self.assertEqual(response.status_code, 302)
        location = response.headers.get('Location', '')
        self.assertEqual(location, '/dashboard')

    # 11. Login Success Without Next Defaults to Dashboard
    def test_login_success_without_next_defaults_to_dashboard(self):
        """Successful login without next parameter must redirect to /dashboard."""
        response = self.client.post('/login', data={
            'username': 'admin',
            'password': Config.USERS['admin']
        })
        self.assertEqual(response.status_code, 302)
        location = response.headers.get('Location', '')
        self.assertEqual(location, '/dashboard')

    # 12. Open Redirect Prevention (Absolute URL)
    def test_login_prevents_external_open_redirect(self):
        """External URL in next parameter must be rejected and fall back safely to /dashboard."""
        response = self.client.post('/login?next=https://evil-attacker.com/malicious', data={
            'username': 'admin',
            'password': Config.USERS['admin']
        })
        self.assertEqual(response.status_code, 302)
        location = response.headers.get('Location', '')
        self.assertEqual(location, '/dashboard')

    # 13. Open Redirect Prevention (Protocol-relative URL)
    def test_login_prevents_protocol_relative_open_redirect(self):
        """Protocol-relative '//evil.com' in next parameter must be rejected and fall back safely to /dashboard."""
        response = self.client.post('/login?next=//evil-attacker.com/malicious', data={
            'username': 'admin',
            'password': Config.USERS['admin']
        })
        self.assertEqual(response.status_code, 302)
        location = response.headers.get('Location', '')
        self.assertEqual(location, '/dashboard')

    # 14. Already Authenticated User Visiting Login
    def test_already_authenticated_user_redirected_from_login(self):
        """Already logged in user visiting '/login' must be redirected to /dashboard without relogin."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        response = self.client.get('/login')
        self.assertEqual(response.status_code, 302)
        location = response.headers.get('Location', '')
        self.assertEqual(location, '/dashboard')

    # 15. Logout Clears Session and Redirects to Landing
    def test_logout_clears_session_and_redirects_to_landing(self):
        """Logging out must clear session and redirect to '/'."""
        with self.client.session_transaction() as sess:
            sess['user_id'] = 'admin'
            sess['username'] = 'admin'

        response = self.client.get('/logout')
        self.assertEqual(response.status_code, 302)
        location = response.headers.get('Location', '')
        self.assertEqual(location, '/')

        # Verify session is empty
        with self.client.session_transaction() as sess:
            self.assertNotIn('user_id', sess)


if __name__ == '__main__':
    unittest.main()

