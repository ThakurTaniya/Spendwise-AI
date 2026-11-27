"""Dataset analytics. Every number here is computed from the CSV with Pandas."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from services.constants import (CATEGORY_LABELS, DATASET_NOTE, EXPENSE_COLUMNS, FILTER_COLUMNS,
                                NON_TUITION_CATEGORIES)
from services.errors import ModelNotReadyError, ValidationError
from services.utils import format_money


class AnalyticsService:
    def __init__(self, data_path: Path, currency: str = "₹"):
        self.data_path = Path(data_path)
        self.currency = currency
        self._df: pd.DataFrame | None = None

    # ---------- data ----------
    @property
    def df(self) -> pd.DataFrame:
        if self._df is None:
            if not self.data_path.exists():
                raise ModelNotReadyError(f"Dataset not found at {self.data_path}. Place student_spending.csv in the data/ folder.")
            df = pd.read_csv(self.data_path)
            df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
            df["total_expenses"] = df[EXPENSE_COLUMNS].sum(axis=1)
            df["non_tuition_expenses"] = df["total_expenses"] - df["tuition"]
            self._df = df
        return self._df

    @property
    def ready(self) -> bool:
        try:
            _ = self.df
            return True
        except ModelNotReadyError:
            return False

    def filter_options(self) -> dict:
        return {col: {"label": label, "values": sorted(self.df[col].unique().tolist())}
                for col, label in FILTER_COLUMNS.items()}

    def _filtered(self, filters: dict | None) -> tuple[pd.DataFrame, dict]:
        df, applied = self.df, {}
        for col, val in (filters or {}).items():
            if col not in FILTER_COLUMNS or val in (None, "", "all"):
                continue
            if val not in set(self.df[col].unique()):
                raise ValidationError(f"Unknown value '{val}' for filter {col}.")
            df = df[df[col] == val]
            applied[col] = val
        return df, applied

    def _fmt(self, v: float) -> str:
        return format_money(v, self.currency)

    # ---------- reusable numbers ----------
    def category_shares(self, include_tuition: bool = False) -> dict:
        """Share of total spending per category over the FULL dataset (sums to 1)."""
        cats = EXPENSE_COLUMNS if include_tuition else NON_TUITION_CATEGORIES
        means = self.df[cats].mean()
        total = means.sum()
        return {c: float(means[c] / total) for c in cats}

    def reference_numbers(self) -> dict:
        df = self.df
        return {
            "students": int(len(df)),
            "avg_monthly_income": float(df["monthly_income"].mean()),
            "avg_financial_aid": float(df["financial_aid"].mean()),
            "avg_total_expenses": float(df["total_expenses"].mean()),
            "avg_non_tuition_expenses": float(df["non_tuition_expenses"].mean()),
            "shares_excluding_tuition": self.category_shares(False),
            "shares_including_tuition": self.category_shares(True),
        }

    # ---------- dashboard ----------
    def dashboard(self, filters: dict | None = None) -> dict:
        df, applied = self._filtered(filters)
        if df.empty:
            return {"empty": True, "filters": applied, "n": 0, "note": DATASET_NOTE}
        cat_avg = df[EXPENSE_COLUMNS].mean()
        total_avg = float(df["total_expenses"].mean())
        categories = [
            {"key": c, "label": CATEGORY_LABELS[c], "average": round(float(cat_avg[c]), 2),
             "share_pct": round(float(cat_avg[c] / cat_avg.sum() * 100), 2)}
            for c in cat_avg.sort_values(ascending=False).index
        ]
        return {
            "empty": False,
            "filters": applied,
            "n": int(len(df)),
            "stats": {
                "total_students": int(len(df)),
                "avg_monthly_income": round(float(df["monthly_income"].mean()), 2),
                "avg_financial_aid": round(float(df["financial_aid"].mean()), 2),
                "avg_total_expenses": round(total_avg, 2),
                "avg_non_tuition_expenses": round(float(df["non_tuition_expenses"].mean()), 2),
                "highest_expenses": float(df["total_expenses"].max()),
                "lowest_expenses": float(df["total_expenses"].min()),
            },
            "categories": categories,
            "income_vs_expenses": self._income_vs_expenses(df),
            "insights": self._insights(df),
            "note": DATASET_NOTE,
        }

    def _income_vs_expenses(self, df: pd.DataFrame) -> dict:
        sample = df.sample(min(len(df), 400), random_state=1)
        scatter = [{"x": float(a), "y": float(b)} for a, b in zip(sample["monthly_income"], sample["total_expenses"])]
        bands = []
        if len(df) >= 10:
            try:
                q = pd.qcut(df["monthly_income"], q=5, duplicates="drop")
                for interval, grp in df.groupby(q, observed=True):
                    bands.append({
                        "label": f"{interval.left:,.0f}–{interval.right:,.0f}",
                        "avg_income": round(float(grp["monthly_income"].mean()), 2),
                        "avg_expenses": round(float(grp["total_expenses"].mean()), 2),
                        "n": int(len(grp)),
                    })
            except ValueError:
                bands = []
        corr = float(df["monthly_income"].corr(df["total_expenses"])) if len(df) >= 3 else None
        return {"scatter": scatter, "bands": bands, "correlation": None if corr is None or np.isnan(corr) else round(corr, 4)}

    def _insights(self, df: pd.DataFrame) -> list[str]:
        out = []
        if len(df) < 2:
            return ["Only one student matches these filters, so no comparisons are available."]
        total = df["total_expenses"].mean()
        non_t = df["non_tuition_expenses"].mean()
        out.append(f"The {len(df)} students in this view spend {self._fmt(total)} on average in total, "
                   f"or {self._fmt(non_t)} excluding tuition.")
        means = df[EXPENSE_COLUMNS].mean()
        top = means.idxmax()
        out.append(f"{CATEGORY_LABELS[top]} is the largest category at {means[top] / means.sum() * 100:.1f}% of total spending.")
        nt = means[NON_TUITION_CATEGORIES]
        top2, low = nt.idxmax(), nt.idxmin()
        out.append(f"Excluding tuition, {CATEGORY_LABELS[top2]} takes the biggest share ({nt[top2] / nt.sum() * 100:.1f}%) "
                   f"and {CATEGORY_LABELS[low]} the smallest ({nt[low] / nt.sum() * 100:.1f}%).")
        if len(df) >= 10:
            r = df["monthly_income"].corr(df["total_expenses"])
            if not np.isnan(r):
                strength = "essentially no" if abs(r) < 0.1 else "a weak" if abs(r) < 0.3 else "a moderate" if abs(r) < 0.5 else "a strong"
                out.append(f"Monthly income and total expenses show {strength} linear relationship (correlation {r:.3f}).")
        best = None
        for col, label in FILTER_COLUMNS.items():
            g = df.groupby(col)["total_expenses"].agg(["mean", "count"])
            g = g[g["count"] >= 5]
            if len(g) >= 2:
                spread = (g["mean"].max() - g["mean"].min()) / total * 100
                if best is None or spread > best[0]:
                    best = (spread, label, g["mean"].idxmax(), g["mean"].idxmin())
        if best:
            spread, label, hi, lo = best
            tone = "small" if spread < 5 else "noticeable"
            out.append(f"By {label.lower()}, average spending is highest for {hi} and lowest for {lo}; "
                       f"the gap is {tone} ({spread:.1f}% of the overall average).")
        aid, inc = df["financial_aid"].mean(), df["monthly_income"].mean()
        if inc > 0:
            out.append(f"Financial aid averages {self._fmt(aid)}, about {aid / inc * 100:.0f}% of average monthly income.")
        return out

    # ---------- analytics page ----------
    def analytics(self, filters: dict | None = None, group_by: str = "major") -> dict:
        if group_by not in FILTER_COLUMNS:
            raise ValidationError(f"group_by must be one of: {', '.join(FILTER_COLUMNS)}")
        df, applied = self._filtered(filters)
        if df.empty:
            return {"empty": True, "filters": applied, "n": 0}
        stats = []
        for c in EXPENSE_COLUMNS:
            s = df[c]
            stats.append({"key": c, "label": CATEGORY_LABELS[c], "mean": round(float(s.mean()), 2),
                          "median": round(float(s.median()), 2), "min": float(s.min()), "max": float(s.max()),
                          "std": round(float(s.std(ddof=0)), 2)})
        ranked = sorted(stats, key=lambda r: r["mean"], reverse=True)
        groups = []
        for value, grp in df.groupby(group_by):
            groups.append({
                "group": value, "n": int(len(grp)),
                "avg_total": round(float(grp["total_expenses"].mean()), 2),
                "avg_income": round(float(grp["monthly_income"].mean()), 2),
                "categories": {c: round(float(grp[c].mean()), 2) for c in EXPENSE_COLUMNS},
            })
        sample = df.sample(min(len(df), 300), random_state=2)
        return {
            "empty": False, "n": int(len(df)), "filters": applied, "group_by": group_by,
            "group_label": FILTER_COLUMNS[group_by],
            "category_stats": stats,
            "highest": ranked[:3], "lowest": ranked[-3:][::-1],
            "groups": groups,
            "labels": CATEGORY_LABELS,
            "income_vs_expenses": self._income_vs_expenses(df),
            "income_vs_category": [
                {"x": float(i), "y": float(f)} for i, f in zip(sample["monthly_income"], sample["food"])
            ],
            "insights": self._insights(df),
            "note": DATASET_NOTE,
        }
