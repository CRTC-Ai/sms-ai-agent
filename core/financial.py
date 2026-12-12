"""
Canonical financial value parser for CRTC.

One module, one parser. All monetary and percentage values across the codebase
must go through here — never inline Decimal(), float(), or regex in callers.

Supported input forms
---------------------
  Dollars  : "$1,234.50"  "1234.50"  "$18"  "18 USD"  "1,234"
  Pct pts  : "18%"  "18 %"  "18"  (with hint=PCT_POINTS)
  Fraction : "0.18"  ".18"  (with hint=PCT_FRACTION)
  Unknown  : None  ""  "n/a"  "unknown"

Explicit unit names
-------------------
  buyer_premium_pct   — percentage points, e.g. 15 means 15 %
  buyer_premium_frac  — fraction, e.g. 0.15 means 15 %
  shipping_amount     — dollar amount
  resale_fee_pct      — percentage points

Never use generic "buyer_premium" or "fee" when units matter.
"""

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Optional, Union


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

class ValueKind(str, Enum):
    DOLLARS = "dollars"
    PCT_POINTS = "pct_points"    # e.g. 18 → 18 %
    PCT_FRACTION = "pct_fraction"  # e.g. 0.18 → 18 %
    UNKNOWN = "unknown"


class CostState(str, Enum):
    KNOWN = "KNOWN"
    UNKNOWN = "UNKNOWN"
    ESTIMATED = "ESTIMATED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True)
class ParsedValue:
    raw: str
    amount: Optional[Decimal]  # None when cost_state != KNOWN
    kind: ValueKind
    cost_state: CostState

    def as_dollars(self) -> Optional[Decimal]:
        """Return amount as dollars, or None if not a dollar value or unknown."""
        if self.cost_state != CostState.KNOWN or self.kind != ValueKind.DOLLARS:
            return None
        return self.amount

    def as_pct_fraction(self) -> Optional[Decimal]:
        """Return value as a 0–1 fraction (18 % → 0.18), or None if not a percentage."""
        if self.cost_state != CostState.KNOWN or self.amount is None:
            return None
        if self.kind == ValueKind.PCT_FRACTION:
            return self.amount
        if self.kind == ValueKind.PCT_POINTS:
            return self.amount / Decimal("100")
        return None

    def as_pct_points(self) -> Optional[Decimal]:
        """Return value as percentage points (0.18 → 18), or None if not a percentage."""
        if self.cost_state != CostState.KNOWN or self.amount is None:
            return None
        if self.kind == ValueKind.PCT_POINTS:
            return self.amount
        if self.kind == ValueKind.PCT_FRACTION:
            return self.amount * Decimal("100")
        return None

    def is_known(self) -> bool:
        return self.cost_state == CostState.KNOWN

    def __str__(self) -> str:
        if self.cost_state != CostState.KNOWN:
            return f"[{self.cost_state.value}]"
        if self.kind == ValueKind.DOLLARS:
            return f"${self.amount:.2f}"
        if self.kind == ValueKind.PCT_POINTS:
            return f"{self.amount}%"
        if self.kind == ValueKind.PCT_FRACTION:
            return f"{self.amount * 100:.2f}%"
        return str(self.amount)


class FinancialParseError(ValueError):
    """Raised when a value cannot be safely interpreted as a financial quantity."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_CURRENCY_SUFFIX = re.compile(r'\s*(USD|CAD|GBP|EUR|AUD)\s*$', re.IGNORECASE)
_THOUSANDS_SEP = re.compile(r'(?<=\d),(?=\d{3})')
_PCT_SUFFIX = re.compile(r'\s*%\s*$')

_NULL_STRINGS = frozenset({"", "none", "null", "n/a", "na", "unknown", "-", "--", "?"})


def _clean_numeric(raw: str) -> str:
    """Strip currency symbols, thousands separators, trailing currency codes."""
    s = raw.strip()
    s = s.replace("$", "")        # remove $ wherever it appears (handles -$100)
    s = _PCT_SUFFIX.sub("", s)
    s = _CURRENCY_SUFFIX.sub("", s)
    s = _THOUSANDS_SEP.sub("", s)
    return s.strip()


def _guard_finite(amount: Decimal, raw: str) -> None:
    """Raise FinancialParseError for NaN or non-finite Decimal values."""
    if amount.is_nan() or not amount.is_finite():
        raise FinancialParseError(f"Non-finite value is not valid: {raw!r}")
    # Additional guard: check float representation
    try:
        f = float(amount)
    except (OverflowError, ValueError):
        raise FinancialParseError(f"Value overflows float range: {raw!r}")
    if math.isnan(f) or math.isinf(f):
        raise FinancialParseError(f"Non-finite value is not valid: {raw!r}")


# ---------------------------------------------------------------------------
# Primary parser
# ---------------------------------------------------------------------------

def parse_financial(
    value: Union[str, int, float, Decimal, None],
    *,
    hint: ValueKind = ValueKind.UNKNOWN,
) -> ParsedValue:
    """
    Parse a financial value from any common representation.

    Parameters
    ----------
    value:
        The raw input.  Accepts str, int, float, Decimal, or None.
    hint:
        Caller's expectation about the unit.  Resolves ambiguity for bare
        numbers like "18" (PCT_POINTS vs DOLLARS vs PCT_FRACTION).

    Returns
    -------
    ParsedValue with explicit kind and cost_state.

    Raises
    ------
    FinancialParseError
        For booleans, NaN, Infinity, negative dollar amounts, impossible
        percentage values, or strings that do not parse as a number.
    """
    # Reject booleans — bool is a subclass of int in Python
    if isinstance(value, bool):
        raise FinancialParseError(
            f"Boolean cannot represent a financial value: {value!r}"
        )

    # None → explicit UNKNOWN (not silently zero)
    if value is None:
        return ParsedValue(
            raw="", amount=None, kind=ValueKind.UNKNOWN, cost_state=CostState.UNKNOWN
        )

    raw = str(value).strip()

    # Null-like strings → UNKNOWN
    if raw.lower() in _NULL_STRINGS:
        return ParsedValue(
            raw=raw, amount=None, kind=ValueKind.UNKNOWN, cost_state=CostState.UNKNOWN
        )

    # Remember structural markers before stripping
    has_dollar = "$" in raw  # handles both $100 and -$100
    has_pct = bool(_PCT_SUFFIX.search(raw))
    has_currency_code = bool(_CURRENCY_SUFFIX.search(raw))

    cleaned = _clean_numeric(raw)

    if cleaned == "":
        return ParsedValue(
            raw=raw, amount=None, kind=ValueKind.UNKNOWN, cost_state=CostState.UNKNOWN
        )

    # Parse to Decimal
    try:
        amount = Decimal(cleaned)
    except InvalidOperation:
        raise FinancialParseError(f"Cannot parse numeric value from: {raw!r}")

    _guard_finite(amount, raw)

    # Determine kind
    if has_pct:
        kind = ValueKind.PCT_POINTS
    elif has_dollar or has_currency_code or hint == ValueKind.DOLLARS:
        kind = ValueKind.DOLLARS
    elif hint == ValueKind.PCT_POINTS:
        kind = ValueKind.PCT_POINTS
    elif hint == ValueKind.PCT_FRACTION:
        kind = ValueKind.PCT_FRACTION
    else:
        # Heuristic: bare number without context
        # Decimal in [0, 1] → fraction; otherwise ambiguous
        if Decimal("0") <= amount <= Decimal("1"):
            kind = ValueKind.PCT_FRACTION
        else:
            # Cannot safely decide between PCT_POINTS and DOLLARS
            kind = ValueKind.UNKNOWN

    # Validation rules per kind
    if kind == ValueKind.DOLLARS:
        if amount < 0:
            raise FinancialParseError(
                f"Negative dollar amount is not valid: {raw!r}"
            )

    elif kind == ValueKind.PCT_POINTS:
        if amount < 0 or amount > 100:
            raise FinancialParseError(
                f"Percentage points must be in [0, 100]: {raw!r}"
            )

    elif kind == ValueKind.PCT_FRACTION:
        if amount < 0 or amount > 1:
            raise FinancialParseError(
                f"Fractional percentage must be in [0, 1]: {raw!r}"
            )

    return ParsedValue(raw=raw, amount=amount, kind=kind, cost_state=CostState.KNOWN)


# ---------------------------------------------------------------------------
# Convenience parsers with explicit unit expectations
# ---------------------------------------------------------------------------

def parse_dollar_amount(value: Union[str, int, float, Decimal, None]) -> ParsedValue:
    """Parse a value that is expected to be a dollar amount."""
    return parse_financial(value, hint=ValueKind.DOLLARS)


def parse_buyer_premium_pct(value: Union[str, int, float, Decimal, None]) -> ParsedValue:
    """
    Parse buyer_premium expressed as percentage POINTS (15 means 15 %).

    Use this everywhere 'buyer_premium_pct' appears.  Never silently treat
    the value as a fraction — if the input looks like a fraction (e.g. 0.15),
    this will return a PCT_FRACTION result which callers must check.
    """
    return parse_financial(value, hint=ValueKind.PCT_POINTS)


def parse_pct_fraction(value: Union[str, int, float, Decimal, None]) -> ParsedValue:
    """Parse a value that is expected to be a 0–1 fraction (0.15 = 15 %)."""
    return parse_financial(value, hint=ValueKind.PCT_FRACTION)


def require_known(parsed: ParsedValue, field_name: str = "value") -> Decimal:
    """
    Assert that a ParsedValue is KNOWN and return its amount.

    Raises FinancialParseError for UNKNOWN / ESTIMATED values.
    Use this at decision boundaries where an unknown cost must NOT be
    silently treated as zero.
    """
    if parsed.cost_state != CostState.KNOWN or parsed.amount is None:
        raise FinancialParseError(
            f"'{field_name}' is {parsed.cost_state.value} — "
            "unknown costs must not be silently treated as zero"
        )
    return parsed.amount
