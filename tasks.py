"""
Task definitions for the Data Cleaning Environment.

Each task provides:
  - A dirty dataset (what the agent starts with)
  - A clean/target dataset (ground truth)
  - A description of what needs to be fixed
  - Difficulty level
  - Max steps allowed
"""

import copy
from typing import Any, Dict, List, Optional
import math


# ============================================================
# TASK 1: fix_formatting (EASY)
# Fix date formats, phone numbers, capitalization, whitespace
# ============================================================

TASK_FIX_FORMATTING_DIRTY = [
    {"name": "  John Smith ", "email": "john@example.com", "phone": "1234567890", "join_date": "01/15/2023", "city": "new york"},
    {"name": "jane DOE  ", "email": "jane@example.com", "phone": "987-654-3210", "join_date": "2023-02-20", "city": "LOS ANGELES"},
    {"name": "Bob Johnson", "email": "bob@example.com", "phone": "(555) 123-4567", "join_date": "March 5, 2023", "city": "chicago"},
    {"name": " alice Williams", "email": "alice@example.com", "phone": "555.987.6543", "join_date": "04-10-2023", "city": "HOUSTON"},
    {"name": "Charlie BROWN ", "email": "charlie@example.com", "phone": "1112223333", "join_date": "2023/05/15", "city": "phoenix"},
    {"name": "  Diana Prince", "email": "diana@example.com", "phone": "222-333-4444", "join_date": "Jun 20, 2023", "city": "PHILADELPHIA"},
    {"name": "Edward norton ", "email": "edward@example.com", "phone": "333.444.5555", "join_date": "07/25/2023", "city": "san antonio"},
    {"name": "Fiona GREEN", "email": "fiona@example.com", "phone": "(444) 555-6666", "join_date": "2023-08-30", "city": "San Diego"},
]

TASK_FIX_FORMATTING_CLEAN = [
    {"name": "John Smith", "email": "john@example.com", "phone": "(123) 456-7890", "join_date": "2023-01-15", "city": "New York"},
    {"name": "Jane Doe", "email": "jane@example.com", "phone": "(987) 654-3210", "join_date": "2023-02-20", "city": "Los Angeles"},
    {"name": "Bob Johnson", "email": "bob@example.com", "phone": "(555) 123-4567", "join_date": "2023-03-05", "city": "Chicago"},
    {"name": "Alice Williams", "email": "alice@example.com", "phone": "(555) 987-6543", "join_date": "2023-04-10", "city": "Houston"},
    {"name": "Charlie Brown", "email": "charlie@example.com", "phone": "(111) 222-3333", "join_date": "2023-05-15", "city": "Phoenix"},
    {"name": "Diana Prince", "email": "diana@example.com", "phone": "(222) 333-4444", "join_date": "2023-06-20", "city": "Philadelphia"},
    {"name": "Edward Norton", "email": "edward@example.com", "phone": "(333) 444-5555", "join_date": "2023-07-25", "city": "San Antonio"},
    {"name": "Fiona Green", "email": "fiona@example.com", "phone": "(444) 555-6666", "join_date": "2023-08-30", "city": "San Diego"},
]


# ============================================================
# TASK 2: dedup_normalize (MEDIUM)
# Remove duplicates + normalize inconsistent categories
# ============================================================

TASK_DEDUP_NORMALIZE_DIRTY = [
    {"id": 1, "product": "Laptop", "category": "Electronics", "price": 999.99, "status": "active", "region": "North America"},
    {"id": 2, "product": "Laptop", "category": "electronics", "price": 999.99, "status": "Active", "region": "N. America"},
    {"id": 3, "product": "Headphones", "category": "ELECTRONICS", "price": 79.99, "status": "active", "region": "Europe"},
    {"id": 4, "product": "Desk Chair", "category": "Furniture", "price": 299.99, "status": "discontinued", "region": "North America"},
    {"id": 5, "product": "Desk Chair", "category": "furniture", "price": 299.99, "status": "Discontinued", "region": "NA"},
    {"id": 6, "product": "Coffee Mug", "category": "Kitchen", "price": 12.99, "status": "active", "region": "Asia Pacific"},
    {"id": 7, "product": "Coffee Mug", "category": "kitchen", "price": 12.99, "status": "ACTIVE", "region": "APAC"},
    {"id": 8, "product": "Notebook", "category": "Stationery", "price": 5.99, "status": "active", "region": "Europe"},
    {"id": 9, "product": "Notebook", "category": "stationery", "price": 5.99, "status": "Active", "region": "EU"},
    {"id": 10, "product": "Monitor", "category": "Electronics", "price": 449.99, "status": "active", "region": "North America"},
    {"id": 11, "product": "Keyboard", "category": "electronics", "price": 49.99, "status": "active", "region": "Asia Pacific"},
    {"id": 12, "product": "Keyboard", "category": "Electronics", "price": 49.99, "status": "ACTIVE", "region": "APAC"},
]

TASK_DEDUP_NORMALIZE_CLEAN = [
    {"id": 1, "product": "Laptop", "category": "Electronics", "price": 999.99, "status": "Active", "region": "North America"},
    {"id": 3, "product": "Headphones", "category": "Electronics", "price": 79.99, "status": "Active", "region": "Europe"},
    {"id": 4, "product": "Desk Chair", "category": "Furniture", "price": 299.99, "status": "Discontinued", "region": "North America"},
    {"id": 6, "product": "Coffee Mug", "category": "Kitchen", "price": 12.99, "status": "Active", "region": "Asia Pacific"},
    {"id": 8, "product": "Notebook", "category": "Stationery", "price": 5.99, "status": "Active", "region": "Europe"},
    {"id": 10, "product": "Monitor", "category": "Electronics", "price": 449.99, "status": "Active", "region": "North America"},
    {"id": 11, "product": "Keyboard", "category": "Electronics", "price": 49.99, "status": "Active", "region": "Asia Pacific"},
]


# ============================================================
# TASK 3: full_pipeline (HARD)
# Missing values, type errors, outliers, duplicates, inconsistent
# categories, formatting — a messy real-world dataset
# ============================================================

TASK_FULL_PIPELINE_DIRTY = [
    {"employee_id": "E001", "name": "  john smith ", "department": "Engineering", "salary": "85000", "hire_date": "01/15/2020", "performance_rating": "4.5", "email": "john@company.com", "status": "full-time"},
    {"employee_id": "E002", "name": "Jane Doe", "department": "engineering", "salary": "92000", "hire_date": "2020-03-20", "performance_rating": "4.2", "email": "jane@company.com", "status": "Full-Time"},
    {"employee_id": "E003", "name": "Bob WILSON", "department": "Marketing", "salary": None, "hire_date": "June 1, 2021", "performance_rating": "3.8", "email": "bob@company.com", "status": "full-time"},
    {"employee_id": "E004", "name": "Alice Chen", "department": "MARKETING", "salary": "78000", "hire_date": "2021-09-15", "performance_rating": None, "email": "alice@company.com", "status": "Part-Time"},
    {"employee_id": "E005", "name": " charlie Adams", "department": "Sales", "salary": "65000", "hire_date": "03/01/2022", "performance_rating": "4.0", "email": "charlie@company.com", "status": "full-time"},
    {"employee_id": "E005", "name": "Charlie Adams", "department": "sales", "salary": "65000", "hire_date": "2022-03-01", "performance_rating": "4.0", "email": "charlie@company.com", "status": "Full-Time"},
    {"employee_id": "E006", "name": "Diana Ross", "department": "Engineering", "salary": "950000", "hire_date": "2022-06-10", "performance_rating": "3.5", "email": "diana@company.com", "status": "contract"},
    {"employee_id": "E007", "name": "  Edward Kim ", "department": "HR", "salary": "72000", "hire_date": "07/20/2022", "performance_rating": "4.1", "email": "edward@company.com", "status": "Full-Time"},
    {"employee_id": "E008", "name": "Fiona O'Brien", "department": "hr", "salary": "68000", "hire_date": "2022-11-05", "performance_rating": "3.9", "email": "fiona@company.com", "status": "full-time"},
    {"employee_id": "E009", "name": "George TANAKA", "department": "Sales", "salary": "71000", "hire_date": "Jan 15, 2023", "performance_rating": "4.3", "email": "george@company.com", "status": "Full-Time"},
    {"employee_id": "E010", "name": "Hannah Lee", "department": "SALES", "salary": "-5000", "hire_date": "2023-04-01", "performance_rating": "5.8", "email": "hannah@company.com", "status": "full-time"},
    {"employee_id": "E011", "name": "Ivan PETROV", "department": "Engineering", "salary": "88000", "hire_date": "2023-06-15", "performance_rating": "4.0", "email": None, "status": "Contract"},
    {"employee_id": "E012", "name": "Julia Martinez ", "department": "marketing", "salary": "76000", "hire_date": "08/01/2023", "performance_rating": "3.7", "email": "julia@company.com", "status": "Part-time"},
]

TASK_FULL_PIPELINE_CLEAN = [
    {"employee_id": "E001", "name": "John Smith", "department": "Engineering", "salary": 85000.0, "hire_date": "2020-01-15", "performance_rating": 4.5, "email": "john@company.com", "status": "Full-Time"},
    {"employee_id": "E002", "name": "Jane Doe", "department": "Engineering", "salary": 92000.0, "hire_date": "2020-03-20", "performance_rating": 4.2, "email": "jane@company.com", "status": "Full-Time"},
    {"employee_id": "E003", "name": "Bob Wilson", "department": "Marketing", "salary": 77000.0, "hire_date": "2021-06-01", "performance_rating": 3.8, "email": "bob@company.com", "status": "Full-Time"},
    {"employee_id": "E004", "name": "Alice Chen", "department": "Marketing", "salary": 78000.0, "hire_date": "2021-09-15", "performance_rating": 4.0, "email": "alice@company.com", "status": "Part-Time"},
    {"employee_id": "E005", "name": "Charlie Adams", "department": "Sales", "salary": 65000.0, "hire_date": "2022-03-01", "performance_rating": 4.0, "email": "charlie@company.com", "status": "Full-Time"},
    {"employee_id": "E006", "name": "Diana Ross", "department": "Engineering", "salary": 95000.0, "hire_date": "2022-06-10", "performance_rating": 3.5, "email": "diana@company.com", "status": "Contract"},
    {"employee_id": "E007", "name": "Edward Kim", "department": "HR", "salary": 72000.0, "hire_date": "2022-07-20", "performance_rating": 4.1, "email": "edward@company.com", "status": "Full-Time"},
    {"employee_id": "E008", "name": "Fiona O'Brien", "department": "HR", "salary": 68000.0, "hire_date": "2022-11-05", "performance_rating": 3.9, "email": "fiona@company.com", "status": "Full-Time"},
    {"employee_id": "E009", "name": "George Tanaka", "department": "Sales", "salary": 71000.0, "hire_date": "2023-01-15", "performance_rating": 4.3, "email": "george@company.com", "status": "Full-Time"},
    {"employee_id": "E010", "name": "Hannah Lee", "department": "Sales", "salary": 71000.0, "hire_date": "2023-04-01", "performance_rating": 4.3, "email": "hannah@company.com", "status": "Full-Time"},
    {"employee_id": "E011", "name": "Ivan Petrov", "department": "Engineering", "salary": 88000.0, "hire_date": "2023-06-15", "performance_rating": 4.0, "email": "unknown@company.com", "status": "Contract"},
    {"employee_id": "E012", "name": "Julia Martinez", "department": "Marketing", "salary": 76000.0, "hire_date": "2023-08-01", "performance_rating": 3.7, "email": "julia@company.com", "status": "Part-Time"},
]


# ============================================================
# Task Registry
# ============================================================

TASKS = {
    "fix_formatting": {
        "description": (
            "Fix formatting issues in a contacts dataset. The dataset has problems with:\n"
            "- Names with extra whitespace and inconsistent capitalization\n"
            "- Phone numbers in various formats (need to be standardized to (XXX) XXX-XXXX)\n"
            "- Dates in various formats (need to be standardized to YYYY-MM-DD)\n"
            "- City names with inconsistent capitalization (need Title Case)\n"
            "Your goal: clean all formatting issues so every cell matches the target format."
        ),
        "difficulty": "easy",
        "dirty_data": TASK_FIX_FORMATTING_DIRTY,
        "clean_data": TASK_FIX_FORMATTING_CLEAN,
        "max_steps": 15,
    },
    "dedup_normalize": {
        "description": (
            "Clean a product catalog by removing duplicate entries and normalizing categories.\n"
            "The dataset has problems with:\n"
            "- Duplicate products (same product listed multiple times with slight variations)\n"
            "- Inconsistent category capitalization (Electronics vs electronics vs ELECTRONICS)\n"
            "- Inconsistent status values (active vs Active vs ACTIVE)\n"
            "- Inconsistent region names (North America vs N. America vs NA)\n"
            "Your goal: remove duplicates (keep first occurrence by id) and normalize all categories."
        ),
        "difficulty": "medium",
        "dirty_data": TASK_DEDUP_NORMALIZE_DIRTY,
        "clean_data": TASK_DEDUP_NORMALIZE_CLEAN,
        "max_steps": 20,
    },
    "full_pipeline": {
        "description": (
            "Perform a full data cleaning pipeline on a messy employee dataset. Issues include:\n"
            "- Names with extra whitespace and inconsistent capitalization\n"
            "- Inconsistent department names (Engineering vs engineering vs ENGINEERING)\n"
            "- Salary stored as strings, some with invalid values (negative, extreme outliers like 950000)\n"
            "- Dates in multiple formats (need YYYY-MM-DD)\n"
            "- Missing values in salary, performance_rating, and email\n"
            "- Duplicate employee records (same employee_id)\n"
            "- Performance ratings out of valid range (should be 0.0-5.0)\n"
            "- Inconsistent status values (full-time vs Full-Time vs contract vs Contract)\n"
            "Your goal: fix ALL issues to produce a clean, consistent dataset.\n"
            "For missing salaries, use the department median. For missing ratings, use the department median.\n"
            "For missing emails, use 'unknown@company.com'. For outlier salaries (>500000 or <0), "
            "replace with department median. For ratings >5.0, replace with department median."
        ),
        "difficulty": "hard",
        "dirty_data": TASK_FULL_PIPELINE_DIRTY,
        "clean_data": TASK_FULL_PIPELINE_CLEAN,
        "max_steps": 30,
    },
}


def get_task(task_name: str) -> Dict[str, Any]:
    if task_name not in TASKS:
        raise ValueError(f"Unknown task: {task_name}. Available: {list(TASKS.keys())}")
    task = TASKS[task_name]
    return {
        "name": task_name,
        "description": task["description"],
        "difficulty": task["difficulty"],
        "dirty_data": copy.deepcopy(task["dirty_data"]),
        "clean_data": copy.deepcopy(task["clean_data"]),
        "max_steps": task["max_steps"],
    }


def compute_similarity_score(current_data: List[Dict], target_data: List[Dict]) -> float:
    """Compute cell-level similarity between current and target datasets.

    Returns a score between 0.0 and 1.0:
      - Row count match is checked first (penalized if different)
      - Then cell-by-cell comparison for matching rows
    """
    if not target_data:
        return 1.0 if not current_data else 0.0

    target_cols = list(target_data[0].keys())
    total_cells = len(target_data) * len(target_cols)

    if total_cells == 0:
        return 1.0

    matching_cells = 0

    # Build a lookup for target rows by index
    for i, target_row in enumerate(target_data):
        if i >= len(current_data):
            # Missing rows contribute 0
            continue

        current_row = current_data[i]
        for col in target_cols:
            target_val = target_row.get(col)
            current_val = current_row.get(col)

            if _values_match(current_val, target_val):
                matching_cells += 1

    # Penalize extra rows
    extra_rows = max(0, len(current_data) - len(target_data))
    penalty = extra_rows * len(target_cols)

    score = matching_cells / (total_cells + penalty) if (total_cells + penalty) > 0 else 0.0
    # Clamp to strictly within (0, 1) — never exactly 0.0 or 1.0
    score = min(max(score, 0.0), 1.0)
    if score <= 0.0:
        score = 0.01
    if score >= 1.0:
        score = 0.99
    return round(score, 4)


def _values_match(val1: Any, val2: Any) -> bool:
    """Check if two values are functionally equivalent."""
    if val1 is None and val2 is None:
        return True
    if val1 is None or val2 is None:
        return False

    # String comparison (case-sensitive, stripped)
    s1 = str(val1).strip()
    s2 = str(val2).strip()

    if s1 == s2:
        return True

    # Numeric comparison
    try:
        n1 = float(s1)
        n2 = float(s2)
        return abs(n1 - n2) < 0.01
    except (ValueError, TypeError):
        pass

    return False


def detect_issues(data: List[Dict], task_name: str) -> List[str]:
    """Detect data quality issues in the current dataset."""
    issues = []

    if not data:
        issues.append("Dataset is empty")
        return issues

    cols = list(data[0].keys())

    # Check for missing values
    for col in cols:
        null_count = sum(1 for row in data if row.get(col) is None or str(row.get(col, "")).strip() == "")
        if null_count > 0:
            issues.append(f"Column '{col}' has {null_count} missing value(s)")

    # Check for whitespace issues
    for col in cols:
        ws_count = sum(1 for row in data if isinstance(row.get(col), str) and row[col] != row[col].strip())
        if ws_count > 0:
            issues.append(f"Column '{col}' has {ws_count} value(s) with leading/trailing whitespace")

    # Check for potential duplicates
    if any(col in cols for col in ["id", "employee_id"]):
        id_col = "id" if "id" in cols else "employee_id"
        ids = [row.get(id_col) for row in data]
        dup_count = len(ids) - len(set(ids))
        if dup_count > 0:
            issues.append(f"Found {dup_count} duplicate(s) based on '{id_col}'")

    # Check for inconsistent capitalization in text columns
    for col in cols:
        vals = [str(row.get(col, "")).strip().lower() for row in data if row.get(col) is not None]
        actual_vals = [str(row.get(col, "")).strip() for row in data if row.get(col) is not None]
        unique_lower = set(vals)
        unique_actual = set(actual_vals)
        if len(unique_lower) < len(unique_actual):
            issues.append(f"Column '{col}' has inconsistent capitalization")

    # Check for mixed date formats
    for col in cols:
        if "date" in col.lower():
            vals = [str(row.get(col, "")) for row in data if row.get(col) is not None]
            has_slash = any("/" in v for v in vals)
            has_dash = any("-" in v and not v.startswith("-") for v in vals)
            has_word = any(any(m in v for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]) for v in vals)
            formats_found = sum([has_slash, has_dash, has_word])
            if formats_found > 1:
                issues.append(f"Column '{col}' has mixed date formats")

    return issues
