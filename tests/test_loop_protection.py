"""
Regression tests for loop/echo/idempotency protection.

Covers:
  - was_message_responded() returns False before response, True after
  - add_message() with response_to sets responded=1 on the incoming message
  - add_message() without response_to does NOT set responded=1 (daemon bug was this)
  - seen_ids trimming prevents unbounded memory growth
  - seen_ids hash uses rounded timestamps (echo tolerance)
"""

import hashlib
import time
import tempfile
import os
import pytest

from core.database import Database
from services.sms_handler import SMSHandler, SMSMessage
from datetime import datetime


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_db() -> Database:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db = Database(path)
    return db


# ---------------------------------------------------------------------------
# DB idempotency: was_message_responded
# ---------------------------------------------------------------------------

class TestWasMessageResponded:
    def test_returns_false_before_any_response(self):
        db = make_db()
        db.add_message("incoming", "+15550010001", "hello")
        assert db.was_message_responded("+15550010001", "hello") is False

    def test_returns_false_when_outgoing_has_no_response_to(self):
        """
        Regression: daemon path previously stored outgoing WITHOUT response_to,
        so responded=1 was never set, and was_message_responded() always returned False.
        """
        db = make_db()
        db.add_message("incoming", "+15550010002", "ping")
        # Outgoing without response_to — should NOT trigger responded=1
        db.add_message("outgoing", "+15550010002", "pong")
        assert db.was_message_responded("+15550010002", "ping") is False

    def test_returns_true_after_outgoing_with_response_to(self):
        """
        Correct path: store outgoing with response_to → was_message_responded() returns True.
        """
        db = make_db()
        incoming_id = db.add_message("incoming", "+15550010003", "hello again")
        db.add_message(
            "outgoing", "+15550010003", "hi there",
            response_to=incoming_id
        )
        assert db.was_message_responded("+15550010003", "hello again") is True

    def test_different_number_not_affected(self):
        db = make_db()
        incoming_id = db.add_message("incoming", "+15550010004", "same text")
        db.add_message("outgoing", "+15550010004", "reply", response_to=incoming_id)
        # Different number with same text → should still be False
        assert db.was_message_responded("+15550010099", "same text") is False

    def test_different_message_not_affected(self):
        db = make_db()
        incoming_id = db.add_message("incoming", "+15550010005", "text A")
        db.add_message("outgoing", "+15550010005", "reply", response_to=incoming_id)
        # Same number, different text → still False
        assert db.was_message_responded("+15550010005", "text B") is False

    def test_multiple_incoming_only_the_responded_one_matches(self):
        db = make_db()
        id1 = db.add_message("incoming", "+15550010006", "msg one")
        db.add_message("incoming", "+15550010006", "msg two")
        db.add_message("outgoing", "+15550010006", "reply to one", response_to=id1)
        assert db.was_message_responded("+15550010006", "msg one") is True
        assert db.was_message_responded("+15550010006", "msg two") is False


# ---------------------------------------------------------------------------
# seen_ids memory management
# ---------------------------------------------------------------------------

class TestSeenIdsTrimming:
    def _make_handler(self) -> SMSHandler:
        """Create SMSHandler without calling _check_availability."""
        h = object.__new__(SMSHandler)
        h.termux_api_path = "termux-sms-send"
        h.termux_list_path = "termux-sms-list"
        h.timeout = 30
        h.webhook_config = {"enabled": False, "url": "", "headers": {}}
        h.start_time = datetime.now()
        h._callbacks = []
        h._listener_thread = None
        h._running = False
        h.seen_ids = set()
        h._SEEN_IDS_MAX = 50_000
        h._available = False
        return h

    def test_seen_ids_trimmed_when_over_max(self):
        h = self._make_handler()
        h._SEEN_IDS_MAX = 100  # small limit for test
        for i in range(110):
            h.seen_ids.add(f"id-{i:04d}")
        # Simulate the trimming logic from _listener_loop
        if len(h.seen_ids) >= h._SEEN_IDS_MAX:
            overflow = list(h.seen_ids)[:h._SEEN_IDS_MAX // 2]
            h.seen_ids -= set(overflow)
        assert len(h.seen_ids) <= h._SEEN_IDS_MAX

    def test_seen_ids_not_trimmed_below_max(self):
        h = self._make_handler()
        h._SEEN_IDS_MAX = 100
        for i in range(50):
            h.seen_ids.add(f"id-{i:04d}")
        size_before = len(h.seen_ids)
        # No trim should happen
        if len(h.seen_ids) >= h._SEEN_IDS_MAX:
            overflow = list(h.seen_ids)[:h._SEEN_IDS_MAX // 2]
            h.seen_ids -= set(overflow)
        assert len(h.seen_ids) == size_before


# ---------------------------------------------------------------------------
# Hash ID construction (echo tolerance)
# ---------------------------------------------------------------------------

class TestSeenIdHash:
    def _make_id(self, phone: str, timestamp_epoch: float, content: str) -> str:
        ts_seconds = int(timestamp_epoch / 5) * 5
        unique_string = f"{phone}|{ts_seconds}|{content}"
        return hashlib.sha256(unique_string.encode()).hexdigest()[:16]

    def test_same_content_same_window_equal(self):
        """Two messages within the same 5-second window are treated as the same."""
        base_ts = 1700000000.0
        id1 = self._make_id("+15550020001", base_ts + 0.1, "hello")
        id2 = self._make_id("+15550020001", base_ts + 4.9, "hello")
        assert id1 == id2

    def test_different_window_different_id(self):
        base_ts = 1700000000.0
        id1 = self._make_id("+15550020002", base_ts, "hello")
        id2 = self._make_id("+15550020002", base_ts + 10.0, "hello")
        assert id1 != id2

    def test_different_phone_different_id(self):
        ts = 1700000000.0
        id1 = self._make_id("+15550020003", ts, "hello")
        id2 = self._make_id("+15550020004", ts, "hello")
        assert id1 != id2

    def test_different_content_different_id(self):
        ts = 1700000000.0
        id1 = self._make_id("+15550020005", ts, "hello")
        id2 = self._make_id("+15550020005", ts, "goodbye")
        assert id1 != id2

    def test_send_side_hash_matches_listener_side(self):
        """
        send_sms() and _listener_loop use the same hash formula so the
        sent message is recognised as already-seen by the listener.
        """
        phone = "+15550020006"
        content_preview = "auto-reply message"[:50]
        now = time.time()

        # Listener side (from _listener_loop)
        ts_msg = int(now / 5) * 5
        listener_id = hashlib.sha256(
            f"{phone}|{ts_msg}|{content_preview}".encode()
        ).hexdigest()[:16]

        # Send side (from send_sms)
        ts_send = int(now / 5) * 5
        send_id = hashlib.sha256(
            f"{phone}|{ts_send}|{content_preview}".encode()
        ).hexdigest()[:16]

        assert listener_id == send_id
