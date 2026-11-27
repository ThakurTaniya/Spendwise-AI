"""Small helpers shared by services."""
import math


def indian_group(n: int) -> str:
    s = str(abs(int(n)))
    if len(s) <= 3:
        body = s
    else:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        body = ",".join(parts + [tail])
    return ("-" if n < 0 else "") + body


def format_money(amount: float, symbol: str = "₹", decimals: int = 0) -> str:
    if amount is None or (isinstance(amount, float) and not math.isfinite(amount)):
        return "n/a"
    if decimals == 0:
        return f"{symbol}{indian_group(round(amount))}"
    whole, frac = f"{abs(amount):.{decimals}f}".split(".")
    sign = "-" if amount < 0 else ""
    return f"{sign}{symbol}{indian_group(int(whole))}.{frac}"


def to_number(value, field: str, *, minimum=None, maximum=None, required=True):
    """Parse a user-supplied number. Returns float, or None if optional & blank."""
    from services.errors import ValidationError

    if value is None or (isinstance(value, str) and value.strip() == ""):
        if required:
            raise ValidationError(f"{field} is required.", details={field: "Required"})
        return None
    if isinstance(value, bool):
        raise ValidationError(f"{field} must be a number.", details={field: "Must be a number"})
    try:
        num = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        raise ValidationError(f"{field} must be a number.", details={field: "Must be a number"})
    if not math.isfinite(num):
        raise ValidationError(f"{field} must be a finite number.", details={field: "Invalid number"})
    if minimum is not None and num < minimum:
        raise ValidationError(f"{field} must be at least {minimum:g}.", details={field: f"Minimum is {minimum:g}"})
    if maximum is not None and num > maximum:
        raise ValidationError(f"{field} must be at most {maximum:g}.", details={field: f"Maximum is {maximum:g}"})
    return num
