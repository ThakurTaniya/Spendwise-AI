"""Deterministic budget calculations. The LLM only explains these numbers; it never makes them."""
from __future__ import annotations

from services.constants import (CATEGORY_LABELS, EXPENSE_COLUMNS, ESSENTIAL_CATEGORIES,
                                FLEXIBLE_CATEGORIES, NON_TUITION_CATEGORIES)
from services.errors import ValidationError
from services.utils import format_money, to_number

PRIORITY_BOOST, REDUCE_FACTOR = 1.25, 0.75
FLEX_CUT_CAP, ESSENTIAL_CUT_CAP = 0.60, 0.15  # max share of a category's spend we will cut


def _allocate(total: int, weights: dict) -> dict:
    """Split an integer total by weights so the parts add up exactly (largest remainder)."""
    raw = {c: total * w for c, w in weights.items()}
    out = {c: int(v) for c, v in raw.items()}
    leftover = total - sum(out.values())
    for c in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[:leftover]:
        out[c] += 1
    return out


class BudgetService:
    def __init__(self, analytics, currency: str = "₹"):
        self.analytics = analytics
        self.currency = currency

    def generate(self, income, savings_target, expected_expenses=None, include_tuition=False,
                 prioritize=None, reduce=None) -> dict:
        income = to_number(income, "Monthly income", minimum=1, maximum=10_000_000)
        savings = to_number(savings_target, "Savings target", minimum=0, maximum=10_000_000)
        expected = to_number(expected_expenses, "Expected expenses", minimum=0, maximum=10_000_000, required=False)
        if savings > income:
            raise ValidationError("Savings target cannot be higher than your monthly income.",
                                  details={"savings_target": "Must not exceed income"})
        include_tuition = bool(include_tuition)
        cats = EXPENSE_COLUMNS if include_tuition else NON_TUITION_CATEGORIES
        prioritize, reduce = list(prioritize or []), list(reduce or [])
        for name, lst in (("prioritize", prioritize), ("reduce", reduce)):
            bad = [c for c in lst if c not in cats]
            if bad:
                raise ValidationError(f"Unknown or excluded categories in '{name}': {', '.join(bad)}")
        if set(prioritize) & set(reduce):
            raise ValidationError("A category cannot be both prioritised and reduced.")

        spendable = income - savings
        base = self.analytics.category_shares(include_tuition)
        weights = {c: base[c] * (PRIORITY_BOOST if c in prioritize else REDUCE_FACTOR if c in reduce else 1.0) for c in cats}
        wsum = sum(weights.values())
        weights = {c: w / wsum for c, w in weights.items()}

        expected_given = expected is not None
        exp_total = expected if expected_given else spendable
        current = _allocate(int(round(exp_total)), weights)
        gap = exp_total - spendable

        cuts = {c: 0.0 for c in cats}
        shortfall = 0.0
        if gap > 0:
            remaining = gap
            for group, cap in ((FLEXIBLE_CATEGORIES, FLEX_CUT_CAP), (ESSENTIAL_CATEGORIES, ESSENTIAL_CUT_CAP)):
                group = [c for c in group if c in cats]
                pool = sum(current[c] * cap for c in group)
                if pool <= 0 or remaining <= 0:
                    continue
                take = min(remaining, pool)
                for c in group:
                    cuts[c] += take * (current[c] * cap) / pool
                remaining -= take
            if include_tuition and remaining > 0:
                take = min(remaining, current["tuition"] * ESSENTIAL_CUT_CAP)
                cuts["tuition"] += take
                remaining -= take
            shortfall = max(0.0, remaining)

        float_budget = {c: current[c] - cuts[c] for c in cats}
        budget = _allocate(int(round(sum(float_budget.values()))), {c: (v / sum(float_budget.values()) if sum(float_budget.values()) else 0) for c, v in float_budget.items()})
        total_budget = sum(budget.values())
        achievable = income - total_budget
        surplus = max(0.0, -gap)

        if gap <= 0:
            status = "within_budget"
        elif shortfall <= 0.5:
            status = "needs_reduction"
        else:
            status = "target_not_feasible"

        rows = []
        for c in sorted(cats, key=lambda k: budget[k], reverse=True):
            change = budget[c] - current[c]
            rows.append({
                "key": c, "label": CATEGORY_LABELS[c],
                "group": "Essential" if c in ESSENTIAL_CATEGORIES else "Flexible" if c in FLEXIBLE_CATEGORIES else "Tuition",
                "estimated_current": current[c], "suggested_budget": budget[c], "change": change,
                "share_pct": round(budget[c] / total_budget * 100, 1) if total_budget else 0,
            })

        sym = self.currency
        fm = lambda v: format_money(v, sym)  # noqa: E731
        recs = [f"Reduce {r['label']} by {fm(-r['change'])} "
                f"({-r['change'] / r['estimated_current'] * 100:.0f}% of its estimated spend)."
                for r in rows if r["change"] < 0 and r["estimated_current"] > 0]
        notes = [
            "Category split uses the proportions of spending observed in the student dataset "
            f"({'including' if include_tuition else 'excluding'} tuition); it is a starting point, not a rule.",
        ]
        if expected_given:
            notes.append("Your expected expenses were divided across categories using those same proportions "
                         "because only a total was entered.")
        if not include_tuition:
            notes.append("Tuition is excluded because the dataset's tuition looks like a per-term cost; "
                         "tick 'include tuition' if you pay it monthly.")
        rate = savings / income * 100
        if rate > 40:
            notes.append(f"A savings rate of {rate:.0f}% is ambitious; make sure essentials stay affordable.")
        if status == "within_budget" and expected_given and surplus > 0:
            recs.append(f"Your expected expenses leave {fm(surplus)} unallocated. Consider adding it to savings.")
        if status == "target_not_feasible":
            recs.append(f"Even after trimming flexible spending and up to {ESSENTIAL_CUT_CAP:.0%} of essentials, "
                        f"you are short by {fm(shortfall)}. Lower the savings target to about "
                        f"{fm(max(0, achievable))}, or look for extra income.")
        if not recs and status == "within_budget":
            recs.append("No cuts are needed: the budget fits within your spendable amount.")

        return {
            "inputs": {"monthly_income": income, "savings_target": savings, "expected_expenses": expected,
                       "include_tuition": include_tuition, "prioritize": prioritize, "reduce": reduce},
            "spendable": round(spendable, 2),
            "expected_total": round(exp_total, 2),
            "gap": round(gap, 2),
            "status": status,
            "total_budget": total_budget,
            "monthly_savings_target": savings,
            "achievable_savings": round(achievable, 2),
            "shortfall": round(shortfall, 2),
            "unallocated_surplus": round(surplus, 2),
            "savings_rate_pct": round(rate, 1),
            "rows": rows,
            "recommendations": recs,
            "notes": notes,
            "currency": sym,
        }

    def summary_lines(self, plan: dict) -> list[str]:
        """Plain-text facts about a plan (used as grounded context for the assistant)."""
        fm = lambda v: format_money(v, self.currency)  # noqa: E731
        lines = [
            f"Budget plan (computed by the app): income {fm(plan['inputs']['monthly_income'])}, savings target "
            f"{fm(plan['monthly_savings_target'])}, spendable {fm(plan['spendable'])}, expected expenses {fm(plan['expected_total'])}, "
            f"status = {plan['status']}.",
        ]
        if plan["shortfall"] > 0:
            lines.append(f"Shortfall after maximum sensible cuts: {fm(plan['shortfall'])}; achievable savings {fm(plan['achievable_savings'])}.")
        lines += [f"  - {r['label']}: estimated {fm(r['estimated_current'])} -> suggested {fm(r['suggested_budget'])}" for r in plan["rows"]]
        return lines
