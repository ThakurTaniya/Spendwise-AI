"""Shared constants: expense categories, labels and groupings."""

EXPENSE_COLUMNS = [
    "tuition", "housing", "food", "transportation", "books_supplies",
    "entertainment", "personal_care", "technology", "health_wellness", "miscellaneous",
]

CATEGORY_LABELS = {
    "tuition": "Tuition",
    "housing": "Housing",
    "food": "Food",
    "transportation": "Transportation",
    "books_supplies": "Books & Supplies",
    "entertainment": "Entertainment",
    "personal_care": "Personal Care",
    "technology": "Technology",
    "health_wellness": "Health & Wellness",
    "miscellaneous": "Miscellaneous",
}

# Used by the budget generator when deciding what to trim first.
ESSENTIAL_CATEGORIES = ["housing", "food", "transportation", "health_wellness", "books_supplies"]
FLEXIBLE_CATEGORIES = ["entertainment", "personal_care", "technology", "miscellaneous"]
NON_TUITION_CATEGORIES = ESSENTIAL_CATEGORIES + FLEXIBLE_CATEGORIES

FILTER_COLUMNS = {
    "gender": "Gender",
    "year_in_school": "Year in school",
    "major": "Major",
    "preferred_payment_method": "Payment method",
}

DATASET_NOTE = (
    "The dataset does not state its currency or time period. Totals include tuition, which is "
    "probably a per-term or yearly cost, so dataset amounts are not directly comparable with a "
    "monthly income. Percentage shares are used for comparisons."
)
