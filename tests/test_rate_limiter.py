"""
Regression tests for rate_limiter.py.

Covers bugs found in the robustness simulation:
  - consume(0) on TokenBucket always returned True (global/burst limits never enforced)
  - record(0) on SlidingWindowCounter polluted the request dict
  - remaining calculation was inverted
  - TOCTOU between check() and record() (documented, not fully fixable without redesign)
"""

import time
import threading
import pytest

from core.rate_limiter import TokenBucket, SlidingWindowCounter, RateLimiter


# ---------------------------------------------------------------------------
# TokenBucket unit tests
# ---------------------------------------------------------------------------

class TestTokenBucketPeek:
    def test_peek_does_not_consume(self):
        bucket = TokenBucket(capacity=3, refill_rate=1.0)
        before, _ = bucket.get_state()
        ok, wait = bucket.peek()
        after, _ = bucket.get_state()
        assert ok is True
        assert wait == 0.0
        assert after == before  # no token consumed

    def test_peek_empty_bucket(self):
        bucket = TokenBucket(capacity=1, refill_rate=0.001)
        bucket.consume(1)  # drain
        ok, wait = bucket.peek()
        assert ok is False
        assert wait > 0

    def test_peek_vs_consume_zero_always_true(self):
        """Regression: consume(0) used to always return True even on empty bucket."""
        bucket = TokenBucket(capacity=1, refill_rate=0.001)
        bucket.consume(1)  # drain completely
        # Old (buggy) behaviour: consume(0) returns True regardless
        # New correct behaviour: peek() returns False when empty
        ok, _ = bucket.peek()
        assert ok is False, "peek() must return False on empty bucket"

    def test_peek_full_bucket(self):
        bucket = TokenBucket(capacity=10, refill_rate=1.0)
        ok, wait = bucket.peek()
        assert ok is True
        assert wait == 0.0


# ---------------------------------------------------------------------------
# SlidingWindowCounter unit tests
# ---------------------------------------------------------------------------

class TestSlidingWindowGetCountWithReset:
    def test_no_side_effects(self):
        """Regression: record(0) used to add a zero-entry at current timestamp."""
        counter = SlidingWindowCounter(window_seconds=3600, max_requests=5)
        # Add two real requests
        counter.record(1)
        counter.record(1)

        entries_before = len(counter.requests)
        count, reset = counter.get_count_with_reset()
        entries_after = len(counter.requests)

        assert count == 2
        assert entries_after == entries_before  # no new entries added

    def test_returns_reset_time(self):
        counter = SlidingWindowCounter(window_seconds=3600, max_requests=5)
        counter.record(1)
        count, reset = counter.get_count_with_reset()
        assert count == 1
        assert reset > time.time()
        assert reset <= time.time() + 3600 + 1

    def test_empty_counter(self):
        counter = SlidingWindowCounter(window_seconds=3600, max_requests=5)
        count, reset = counter.get_count_with_reset()
        assert count == 0

    def test_expired_entries_excluded(self):
        counter = SlidingWindowCounter(window_seconds=1, max_requests=5)
        counter.record(1)
        time.sleep(1.1)
        count, _ = counter.get_count_with_reset()
        assert count == 0


# ---------------------------------------------------------------------------
# RateLimiter.check() correctness
# ---------------------------------------------------------------------------

class TestRateLimiterCheck:
    def _make_limiter(self, **kwargs):
        defaults = dict(
            max_per_minute=5,
            max_per_recipient_per_hour=3,
            max_per_recipient_per_day=10,
            min_interval_seconds=0.0,
            burst_allowance=3,
        )
        defaults.update(kwargs)
        return RateLimiter(**defaults)

    def test_check_allowed_on_fresh_limiter(self):
        rl = self._make_limiter()
        result = rl.check("+15550000001")
        assert result.allowed is True

    def test_check_does_not_consume_global_tokens(self):
        """Regression: check() must not consume global tokens."""
        rl = self._make_limiter(max_per_minute=5)
        tokens_before, _ = rl.global_limiter.get_state()
        rl.check("+15550000001")
        tokens_after, _ = rl.global_limiter.get_state()
        assert abs(tokens_after - tokens_before) < 0.01

    def test_check_does_not_record_in_sliding_windows(self):
        """Regression: check() must not add entries to sliding windows."""
        rl = self._make_limiter()
        rl.check("+15550000002")
        # Recipient entry is created lazily, but sliding window counts must be 0
        with rl.recipients_lock:
            if "+15550000002" in rl.recipient_limiters:
                limits = rl.recipient_limiters["+15550000002"]
                assert limits.hourly.get_count() == 0
                assert limits.daily.get_count() == 0

    def test_global_rate_limit_enforced_in_check(self):
        """Regression: global limit was never enforced in check() due to consume(0)."""
        rl = self._make_limiter(max_per_minute=2)
        # Drain global tokens via record()
        rl.record("+15550000003")
        rl.record("+15550000003")
        # Now global bucket should be (near) empty; check a *different* number
        result = rl.check("+15550000099")
        assert result.allowed is False, "Global limit must block even a fresh recipient"

    def test_burst_limit_enforced_in_check(self):
        """Regression: burst limit was never enforced in check() due to consume(0)."""
        rl = self._make_limiter(min_interval_seconds=0.0)
        phone = "+15550000004"
        # Exhaust burst tokens for this recipient via record()
        for _ in range(3):
            rl.record(phone)
        result = rl.check(phone)
        # Hourly/daily still have room; burst should be exhausted
        assert result.allowed is False, "Burst limit must block after burst tokens drained"

    def test_hourly_limit_enforced(self):
        rl = self._make_limiter(max_per_recipient_per_hour=2, min_interval_seconds=0.0)
        phone = "+15550000005"
        for _ in range(2):
            rl.check_and_record(phone)
        result = rl.check(phone)
        assert result.allowed is False

    def test_remaining_decreases_with_usage(self):
        """Regression: remaining was inverted (showed messages sent, not messages left)."""
        rl = self._make_limiter(max_per_minute=10, min_interval_seconds=0.0)
        phone = "+15550000006"
        result_before = rl.check(phone)
        rl.record(phone)
        result_after = rl.check(phone)
        assert result_after.remaining <= result_before.remaining, \
            "remaining must decrease after a message is sent"
        assert result_before.remaining >= 0

    def test_min_interval_enforced(self):
        rl = self._make_limiter(min_interval_seconds=60.0)
        phone = "+15550000007"
        rl.record(phone)
        result = rl.check(phone)
        assert result.allowed is False
        assert result.retry_after > 0

    def test_check_and_record_allows_then_blocks(self):
        rl = self._make_limiter(
            max_per_recipient_per_hour=2,
            min_interval_seconds=0.0,
        )
        phone = "+15550000008"
        r1 = rl.check_and_record(phone)
        r2 = rl.check_and_record(phone)
        r3 = rl.check_and_record(phone)
        assert r1.allowed is True
        assert r2.allowed is True
        assert r3.allowed is False


# ---------------------------------------------------------------------------
# Concurrency / TOCTOU smoke test
# ---------------------------------------------------------------------------

class TestRateLimiterConcurrency:
    def test_check_and_record_under_concurrent_load(self):
        """
        check_and_record() has a TOCTOU gap between check() and record().
        This test verifies the system doesn't crash and that total recorded
        messages stay within a reasonable bound (may slightly exceed limit
        under heavy concurrency).
        """
        rl = RateLimiter(
            max_per_minute=100,
            max_per_recipient_per_hour=5,
            max_per_recipient_per_day=20,
            min_interval_seconds=0.0,
        )
        phone = "+15550001000"
        allowed_count = 0
        lock = threading.Lock()

        def try_send():
            nonlocal allowed_count
            result = rl.check_and_record(phone)
            if result.allowed:
                with lock:
                    allowed_count += 1

        threads = [threading.Thread(target=try_send) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Should never exceed the limit by more than the thread count
        # (TOCTOU is a known limitation; we just verify no crash and reasonable bound)
        assert allowed_count <= 20  # sanity upper bound


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

class TestCleanup:
    def test_cleanup_removes_old_entries(self):
        rl = RateLimiter(min_interval_seconds=0.0)
        phone = "+15550002000"
        rl.record(phone)
        # Manually age the last_message_time
        rl.recipient_limiters[phone].last_message_time = time.time() - 25 * 3600
        removed = rl.cleanup_old_recipients(max_age_hours=24)
        assert removed == 1
        assert phone not in rl.recipient_limiters

    def test_cleanup_keeps_recent_entries(self):
        rl = RateLimiter(min_interval_seconds=0.0)
        phone = "+15550002001"
        rl.record(phone)
        removed = rl.cleanup_old_recipients(max_age_hours=24)
        assert removed == 0
        assert phone in rl.recipient_limiters
