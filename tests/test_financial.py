"""
Regression tests for core/financial.py — canonical financial parser.

Covers every category from the CRTC master development direction:
  zero, negative, NaN, Infinity, huge numbers, malformed currency,
  malformed percentages, booleans, ambiguous bare numbers,
  dollar/percentage/fraction distinctions, unknown-cost semantics.
"""

import math
import pytest
from decimal import Decimal

from core.financial import (
    CostState,
    FinancialParseError,
    ParsedValue,
    ValueKind,
    parse_buyer_premium_pct,
    parse_dollar_amount,
    parse_financial,
    parse_pct_fraction,
    require_known,
)


# ---------------------------------------------------------------------------
# Dollar amounts
# ---------------------------------------------------------------------------

class TestDollarAmounts:
    def test_simple_integer(self):
        v = parse_dollar_amount("1234")
        assert v.kind == ValueKind.DOLLARS
        assert v.amount == Decimal("1234")
        assert v.cost_state == CostState.KNOWN

    def test_decimal(self):
        v = parse_dollar_amount("1234.50")
        assert v.amount == Decimal("1234.50")

    def test_dollar_sign_prefix(self):
        v = parse_financial("$1,234.50")
        assert v.kind == ValueKind.DOLLARS
        assert v.amount == Decimal("1234.50")

    def test_dollar_sign_no_cents(self):
        v = parse_financial("$18")
        assert v.kind == ValueKind.DOLLARS
        assert v.amount == Decimal("18")

    def test_thousands_separator(self):
        v = parse_financial("$1,234")
        assert v.amount == Decimal("1234")

    def test_usd_suffix(self):
        v = parse_financial("18 USD")
        assert v.kind == ValueKind.DOLLARS
        assert v.amount == Decimal("18")

    def test_cad_suffix(self):
        v = parse_financial("1500 CAD", hint=ValueKind.DOLLARS)
        assert v.kind == ValueKind.DOLLARS
        assert v.amount == Decimal("1500")

    def test_zero_dollars_allowed(self):
        v = parse_dollar_amount("0")
        assert v.amount == Decimal("0")

    def test_zero_dollar_string(self):
        v = parse_dollar_amount("$0.00")
        assert v.amount == Decimal("0.00")

    def test_negative_dollar_raises(self):
        with pytest.raises(FinancialParseError, match="Negative"):
            parse_dollar_amount("-50")

    def test_negative_dollar_with_sign_raises(self):
        with pytest.raises(FinancialParseError, match="Negative"):
            parse_financial("-$100")

    def test_large_dollar_amount(self):
        v = parse_dollar_amount("9999999.99")
        assert v.amount == Decimal("9999999.99")


# ---------------------------------------------------------------------------
# Percentage points
# ---------------------------------------------------------------------------

class TestPercentagePoints:
    def test_pct_suffix(self):
        v = parse_financial("18%")
        assert v.kind == ValueKind.PCT_POINTS
        assert v.amount == Decimal("18")

    def test_pct_with_space(self):
        v = parse_financial("18 %")
        assert v.kind == ValueKind.PCT_POINTS
        assert v.amount == Decimal("18")

    def test_pct_hint(self):
        v = parse_financial("18", hint=ValueKind.PCT_POINTS)
        assert v.kind == ValueKind.PCT_POINTS
        assert v.amount == Decimal("18")

    def test_buyer_premium_pct_convenience(self):
        v = parse_buyer_premium_pct("15")
        assert v.kind == ValueKind.PCT_POINTS
        assert v.as_pct_fraction() == Decimal("0.15")

    def test_buyer_premium_zero(self):
        v = parse_buyer_premium_pct("0")
        assert v.amount == Decimal("0")

    def test_buyer_premium_100(self):
        v = parse_buyer_premium_pct("100")
        assert v.amount == Decimal("100")

    def test_negative_pct_raises(self):
        with pytest.raises(FinancialParseError):
            parse_financial("-5%")

    def test_over_100_pct_raises(self):
        with pytest.raises(FinancialParseError, match=r"\[0, 100\]"):
            parse_financial("101%")

    def test_as_pct_fraction_conversion(self):
        v = parse_financial("18%")
        assert v.as_pct_fraction() == Decimal("18") / Decimal("100")

    def test_as_pct_points_identity(self):
        v = parse_financial("18%")
        assert v.as_pct_points() == Decimal("18")


# ---------------------------------------------------------------------------
# Fractional percentages
# ---------------------------------------------------------------------------

class TestFractionalPercentages:
    def test_bare_zero_one_range(self):
        v = parse_financial("0.18")
        assert v.kind == ValueKind.PCT_FRACTION
        assert v.amount == Decimal("0.18")

    def test_leading_dot(self):
        v = parse_financial(".18")
        assert v.kind == ValueKind.PCT_FRACTION
        assert v.amount == Decimal(".18")

    def test_exactly_one(self):
        v = parse_financial("1")
        assert v.kind == ValueKind.PCT_FRACTION
        assert v.amount == Decimal("1")

    def test_exactly_zero(self):
        v = parse_financial("0")
        assert v.kind == ValueKind.PCT_FRACTION
        assert v.amount == Decimal("0")

    def test_pct_fraction_hint(self):
        v = parse_pct_fraction("0.15")
        assert v.kind == ValueKind.PCT_FRACTION
        assert v.as_pct_points() == Decimal("15")

    def test_negative_fraction_raises(self):
        with pytest.raises(FinancialParseError):
            parse_pct_fraction("-0.1")

    def test_over_one_fraction_raises(self):
        with pytest.raises(FinancialParseError, match=r"\[0, 1\]"):
            parse_pct_fraction("1.5")

    def test_as_pct_points_conversion(self):
        v = parse_pct_fraction("0.185")
        assert v.as_pct_points() == Decimal("18.5")


# ---------------------------------------------------------------------------
# Unknown / null inputs
# ---------------------------------------------------------------------------

class TestUnknownInputs:
    def test_none_is_unknown(self):
        v = parse_financial(None)
        assert v.cost_state == CostState.UNKNOWN
        assert v.amount is None

    def test_empty_string_is_unknown(self):
        v = parse_financial("")
        assert v.cost_state == CostState.UNKNOWN

    def test_none_string_is_unknown(self):
        v = parse_financial("none")
        assert v.cost_state == CostState.UNKNOWN

    def test_null_string_is_unknown(self):
        v = parse_financial("null")
        assert v.cost_state == CostState.UNKNOWN

    def test_na_is_unknown(self):
        v = parse_financial("n/a")
        assert v.cost_state == CostState.UNKNOWN

    def test_unknown_string_is_unknown(self):
        v = parse_financial("unknown")
        assert v.cost_state == CostState.UNKNOWN

    def test_dash_is_unknown(self):
        v = parse_financial("-")
        assert v.cost_state == CostState.UNKNOWN

    def test_question_mark_is_unknown(self):
        v = parse_financial("?")
        assert v.cost_state == CostState.UNKNOWN

    def test_unknown_has_no_dollars(self):
        v = parse_financial(None)
        assert v.as_dollars() is None

    def test_unknown_has_no_pct_fraction(self):
        v = parse_financial(None)
        assert v.as_pct_fraction() is None


# ---------------------------------------------------------------------------
# Invalid / malformed inputs that must NOT produce a valid verdict
# ---------------------------------------------------------------------------

class TestInvalidInputs:
    def test_nan_string_raises(self):
        with pytest.raises(FinancialParseError, match="[Nn]on-finite|[Nn]aN|Cannot parse"):
            parse_financial("NaN")

    def test_nan_float_raises(self):
        with pytest.raises(FinancialParseError):
            parse_financial(float("nan"))

    def test_infinity_raises(self):
        with pytest.raises(FinancialParseError):
            parse_financial(float("inf"))

    def test_negative_infinity_raises(self):
        with pytest.raises(FinancialParseError):
            parse_financial(float("-inf"))

    def test_bool_true_raises(self):
        with pytest.raises(FinancialParseError, match="Boolean"):
            parse_financial(True)

    def test_bool_false_raises(self):
        with pytest.raises(FinancialParseError, match="Boolean"):
            parse_financial(False)

    def test_malformed_currency_string_raises(self):
        with pytest.raises(FinancialParseError, match="Cannot parse"):
            parse_financial("$abc")

    def test_alpha_string_raises(self):
        with pytest.raises(FinancialParseError, match="Cannot parse"):
            parse_financial("free")

    def test_embedded_alpha_raises(self):
        with pytest.raises(FinancialParseError):
            parse_financial("15k")

    def test_multiple_decimal_points_raises(self):
        with pytest.raises(FinancialParseError):
            parse_financial("1.2.3")

    def test_overflow_raises(self):
        # 1e999 overflows float
        with pytest.raises(FinancialParseError):
            parse_financial("1" + "0" * 999)


# ---------------------------------------------------------------------------
# Type coercions
# ---------------------------------------------------------------------------

class TestTypeCoercions:
    def test_int_input(self):
        v = parse_dollar_amount(100)
        assert v.amount == Decimal("100")

    def test_float_input(self):
        v = parse_dollar_amount(49.99)
        assert v.amount == pytest.approx(Decimal("49.99"), rel=Decimal("0.001"))

    def test_decimal_input(self):
        v = parse_dollar_amount(Decimal("149.95"))
        assert v.amount == Decimal("149.95")

    def test_zero_int(self):
        v = parse_dollar_amount(0)
        assert v.amount == Decimal("0")

    def test_negative_float_dollar_raises(self):
        with pytest.raises(FinancialParseError, match="Negative"):
            parse_dollar_amount(-10.0)


# ---------------------------------------------------------------------------
# require_known guard
# ---------------------------------------------------------------------------

class TestRequireKnown:
    def test_known_value_returns_amount(self):
        v = parse_dollar_amount("150")
        assert require_known(v, "shipping") == Decimal("150")

    def test_unknown_raises(self):
        v = parse_financial(None)
        with pytest.raises(FinancialParseError, match="unknown costs must not"):
            require_known(v, "shipping")

    def test_unknown_error_names_field(self):
        v = parse_financial(None)
        with pytest.raises(FinancialParseError, match="shipping"):
            require_known(v, "shipping")


# ---------------------------------------------------------------------------
# ParsedValue helper methods
# ---------------------------------------------------------------------------

class TestParsedValueHelpers:
    def test_as_dollars_returns_none_for_pct(self):
        v = parse_financial("18%")
        assert v.as_dollars() is None

    def test_as_pct_fraction_returns_none_for_dollars(self):
        v = parse_dollar_amount("150")
        assert v.as_pct_fraction() is None

    def test_is_known_true(self):
        v = parse_dollar_amount("50")
        assert v.is_known() is True

    def test_is_known_false(self):
        v = parse_financial(None)
        assert v.is_known() is False

    def test_str_dollars(self):
        v = parse_dollar_amount("1234.5")
        assert str(v) == "$1234.50"

    def test_str_pct_points(self):
        v = parse_financial("18%")
        assert str(v) == "18%"

    def test_str_unknown(self):
        v = parse_financial(None)
        assert "[UNKNOWN]" in str(v)

    def test_round_trip_pct_fraction(self):
        v = parse_pct_fraction("0.185")
        assert v.as_pct_fraction() == Decimal("0.185")
        assert v.as_pct_points() == Decimal("18.5")


# ---------------------------------------------------------------------------
# Ambiguous bare numbers (heuristic)
# ---------------------------------------------------------------------------

class TestAmbiguousBareNumbers:
    def test_bare_18_without_hint_is_unknown_kind(self):
        """18 without context could be $18 or 18% — must be UNKNOWN kind, not silently one."""
        v = parse_financial("18")
        assert v.kind == ValueKind.UNKNOWN
        assert v.cost_state == CostState.KNOWN  # we do have a numeric value
        assert v.amount == Decimal("18")

    def test_bare_0_18_is_fraction(self):
        v = parse_financial("0.18")
        assert v.kind == ValueKind.PCT_FRACTION

    def test_hint_resolves_ambiguity_to_dollars(self):
        v = parse_financial("18", hint=ValueKind.DOLLARS)
        assert v.kind == ValueKind.DOLLARS

    def test_hint_resolves_ambiguity_to_pct(self):
        v = parse_financial("18", hint=ValueKind.PCT_POINTS)
        assert v.kind == ValueKind.PCT_POINTS
