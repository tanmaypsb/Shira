import unittest

from log_detector import ERROR_PATTERNS


class TestLogPatterns(unittest.TestCase):
    def test_http_500_access_log_is_detected(self):
        message = 'INFO: 127.0.0.1:1234 - "GET /orders HTTP/1.1" 500 Internal Server Error'
        self.assertRegex(message, ERROR_PATTERNS["http_5xx"])

    def test_http_503_access_log_is_detected(self):
        message = 'INFO: 127.0.0.1:1234 - "GET /health HTTP/1.1" 503 Service Unavailable'
        self.assertRegex(message, ERROR_PATTERNS["http_5xx"])

    def test_timeout_message_is_detected(self):
        message = "ERROR: upstream request timed out"
        self.assertRegex(message, ERROR_PATTERNS["timeout"])

    def test_database_connection_failure_is_detected(self):
        message = "ERROR: PostgreSQL connection refused"
        self.assertRegex(
            message,
            ERROR_PATTERNS["database_connection_failure"],
        )

    def test_normal_http_200_is_not_detected(self):
        message = 'INFO: 127.0.0.1:1234 - "GET /orders HTTP/1.1" 200 OK'
        self.assertNotRegex(message, ERROR_PATTERNS["http_5xx"])

    def test_normal_health_log_is_not_detected_as_timeout(self):
        message = 'INFO: 127.0.0.1:1234 - "GET /health HTTP/1.1" 200 OK'
        self.assertNotRegex(message, ERROR_PATTERNS["timeout"])

    def test_unrelated_database_message_is_not_detected(self):
        message = "INFO: database connection pool initialized"
        self.assertNotRegex(
            message,
            ERROR_PATTERNS["database_connection_failure"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
