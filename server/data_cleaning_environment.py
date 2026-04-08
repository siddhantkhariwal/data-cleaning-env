"""
Data Cleaning Environment — server-side implementation.

Implements the OpenEnv Environment interface for data cleaning tasks.
The agent receives a dirty dataset and must issue cleaning commands
to transform it into the target clean dataset.
"""

import copy
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from openenv.core.env_server.interfaces import Environment
from data_cleaning_env.models import DataCleaningAction, DataCleaningObservation, DataCleaningState
from data_cleaning_env.tasks import TASKS, get_task, compute_similarity_score, detect_issues


AVAILABLE_COMMANDS = [
    "fix_date_format",
    "fix_phone_format",
    "fix_capitalization",
    "trim_whitespace",
    "fill_missing",
    "remove_duplicates",
    "normalize_categories",
    "fix_data_type",
    "remove_outliers",
    "drop_column",
    "rename_column",
    "replace_values",
]


class DataCleaningEnvironment(Environment[DataCleaningAction, DataCleaningObservation, DataCleaningState]):
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        self._state = DataCleaningState()
        self._current_data: List[Dict[str, Any]] = []
        self._target_data: List[Dict[str, Any]] = []
        self._task_description: str = ""
        self._max_steps: int = 20
        self._previous_score: float = 0.0
        self._actions_taken: List[str] = []

    def reset(self, seed: Optional[int] = None, episode_id: Optional[str] = None, **kwargs) -> DataCleaningObservation:
        task_name = kwargs.get("task_name", "fix_formatting")
        task = get_task(task_name)

        self._current_data = task["dirty_data"]
        self._target_data = task["clean_data"]
        self._task_description = task["description"]
        self._max_steps = task["max_steps"]
        self._previous_score = compute_similarity_score(self._current_data, self._target_data)
        self._actions_taken = []

        self._state = DataCleaningState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            task_name=task_name,
            current_data=copy.deepcopy(self._current_data),
            target_data=copy.deepcopy(self._target_data),
            actions_taken=[],
            current_score=self._previous_score,
            max_steps=self._max_steps,
        )

        return self._build_observation(
            action_feedback=f"Environment reset. Task: {task_name} ({task['difficulty']}). Clean the dataset!",
            done=False,
            reward=0.0,
        )

    def step(self, action: DataCleaningAction, timeout_s: Optional[float] = None, **kwargs) -> DataCleaningObservation:
        if self._state.step_count >= self._max_steps:
            return self._build_observation(
                action_feedback="Maximum steps reached. Episode is done.",
                done=True,
                reward=0.0,
            )

        self._state.step_count += 1
        command = action.command.strip().lower()
        params = action.params

        # Execute the cleaning command
        feedback = self._execute_command(command, params)
        self._actions_taken.append(f"{command}({params})")
        self._state.actions_taken = self._actions_taken.copy()

        # Compute new score and reward
        new_score = compute_similarity_score(self._current_data, self._target_data)
        reward = new_score - self._previous_score  # Reward = improvement

        # Small penalty for invalid/no-op actions
        if "Error" in feedback or "Unknown" in feedback:
            reward = -0.05

        # Bonus for reaching near-perfect score
        done = False
        if new_score >= 0.98:
            reward += 0.1  # Completion bonus
            done = True
            feedback += " Near-perfect score achieved!"

        if self._state.step_count >= self._max_steps:
            done = True
            feedback += " Maximum steps reached."

        self._previous_score = new_score
        self._state.current_score = new_score
        self._state.current_data = copy.deepcopy(self._current_data)

        return self._build_observation(
            action_feedback=feedback,
            done=done,
            reward=round(reward, 4),
        )

    @property
    def state(self) -> DataCleaningState:
        return self._state

    def _build_observation(self, action_feedback: str, done: bool, reward: float) -> DataCleaningObservation:
        # Build column info
        column_info = []
        if self._current_data:
            cols = list(self._current_data[0].keys())
            for col in cols:
                vals = [row.get(col) for row in self._current_data]
                non_null = [v for v in vals if v is not None and str(v).strip() != ""]
                column_info.append({
                    "name": col,
                    "dtype": type(non_null[0]).__name__ if non_null else "unknown",
                    "null_count": len(vals) - len(non_null),
                    "unique_values": len(set(str(v) for v in non_null)),
                    "sample_values": [str(v) for v in non_null[:3]],
                })

        # Dataset preview (first 10 rows as formatted string)
        preview_lines = []
        if self._current_data:
            cols = list(self._current_data[0].keys())
            header = " | ".join(cols)
            preview_lines.append(header)
            preview_lines.append("-" * len(header))
            for row in self._current_data[:10]:
                line = " | ".join(str(row.get(c, "")) for c in cols)
                preview_lines.append(line)
            if len(self._current_data) > 10:
                preview_lines.append(f"... ({len(self._current_data) - 10} more rows)")

        issues = detect_issues(self._current_data, self._state.task_name)

        return DataCleaningObservation(
            task_description=self._task_description,
            dataset_preview="\n".join(preview_lines),
            column_info=column_info,
            row_count=len(self._current_data),
            data_quality_score=compute_similarity_score(self._current_data, self._target_data),
            action_feedback=action_feedback,
            available_commands=AVAILABLE_COMMANDS,
            issues_detected=issues,
            done=done,
            reward=reward,
        )

    # ============================================================
    # Command implementations
    # ============================================================

    def _execute_command(self, command: str, params: Dict[str, Any]) -> str:
        handlers = {
            "fix_date_format": self._cmd_fix_date_format,
            "fix_phone_format": self._cmd_fix_phone_format,
            "fix_capitalization": self._cmd_fix_capitalization,
            "trim_whitespace": self._cmd_trim_whitespace,
            "fill_missing": self._cmd_fill_missing,
            "remove_duplicates": self._cmd_remove_duplicates,
            "normalize_categories": self._cmd_normalize_categories,
            "fix_data_type": self._cmd_fix_data_type,
            "remove_outliers": self._cmd_remove_outliers,
            "drop_column": self._cmd_drop_column,
            "rename_column": self._cmd_rename_column,
            "replace_values": self._cmd_replace_values,
        }

        handler = handlers.get(command)
        if not handler:
            return f"Unknown command: '{command}'. Available: {AVAILABLE_COMMANDS}"

        try:
            return handler(params)
        except Exception as e:
            return f"Error executing '{command}': {str(e)}"

    def _cmd_trim_whitespace(self, params: Dict) -> str:
        column = params.get("column")
        if not column:
            # Trim all string columns
            count = 0
            for row in self._current_data:
                for k, v in row.items():
                    if isinstance(v, str) and v != v.strip():
                        row[k] = v.strip()
                        count += 1
            return f"Trimmed whitespace from {count} cell(s) across all columns."

        count = 0
        for row in self._current_data:
            if column in row and isinstance(row[column], str):
                trimmed = row[column].strip()
                if trimmed != row[column]:
                    row[column] = trimmed
                    count += 1
        return f"Trimmed whitespace from {count} cell(s) in column '{column}'."

    def _cmd_fix_capitalization(self, params: Dict) -> str:
        column = params.get("column")
        style = params.get("style", "title")  # title, upper, lower
        if not column:
            return "Error: 'column' parameter is required."

        count = 0
        for row in self._current_data:
            if column in row and isinstance(row[column], str):
                old = row[column].strip()
                if style == "title":
                    new = old.title()
                elif style == "upper":
                    new = old.upper()
                elif style == "lower":
                    new = old.lower()
                else:
                    new = old.title()
                if new != old:
                    row[column] = new
                    count += 1
        return f"Fixed capitalization ({style}) for {count} cell(s) in column '{column}'."

    def _cmd_fix_date_format(self, params: Dict) -> str:
        column = params.get("column")
        target_format = "%Y-%m-%d"
        if not column:
            return "Error: 'column' parameter is required."

        date_patterns = [
            ("%m/%d/%Y", None),
            ("%Y-%m-%d", None),
            ("%B %d, %Y", None),
            ("%b %d, %Y", None),
            ("%m-%d-%Y", None),
            ("%Y/%m/%d", None),
            ("%d/%m/%Y", None),
        ]

        count = 0
        for row in self._current_data:
            if column not in row or row[column] is None:
                continue
            val = str(row[column]).strip()
            for fmt, _ in date_patterns:
                try:
                    parsed = datetime.strptime(val, fmt)
                    new_val = parsed.strftime(target_format)
                    if new_val != val:
                        row[column] = new_val
                        count += 1
                    break
                except ValueError:
                    continue
        return f"Standardized {count} date(s) in column '{column}' to YYYY-MM-DD format."

    def _cmd_fix_phone_format(self, params: Dict) -> str:
        column = params.get("column")
        if not column:
            return "Error: 'column' parameter is required."

        count = 0
        for row in self._current_data:
            if column not in row or row[column] is None:
                continue
            val = str(row[column]).strip()
            digits = re.sub(r'\D', '', val)
            if len(digits) == 10:
                formatted = f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
                if formatted != val:
                    row[column] = formatted
                    count += 1
        return f"Standardized {count} phone number(s) in column '{column}' to (XXX) XXX-XXXX format."

    def _cmd_fill_missing(self, params: Dict) -> str:
        column = params.get("column")
        strategy = params.get("strategy", "value")
        fill_value = params.get("value")

        if not column:
            return "Error: 'column' parameter is required."

        # Gather non-null values for statistical strategies
        non_null = []
        for row in self._current_data:
            v = row.get(column)
            if v is not None and str(v).strip() != "":
                try:
                    non_null.append(float(v))
                except (ValueError, TypeError):
                    non_null.append(v)

        if strategy == "mean" and non_null and all(isinstance(v, (int, float)) for v in non_null):
            fill_value = round(sum(non_null) / len(non_null), 2)
        elif strategy == "median" and non_null and all(isinstance(v, (int, float)) for v in non_null):
            sorted_vals = sorted(non_null)
            n = len(sorted_vals)
            fill_value = sorted_vals[n // 2] if n % 2 else round((sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2, 2)
        elif strategy == "mode" and non_null:
            from collections import Counter
            fill_value = Counter(non_null).most_common(1)[0][0]
        elif strategy == "value" and fill_value is None:
            return "Error: 'value' parameter required when strategy is 'value'."

        count = 0
        for row in self._current_data:
            if row.get(column) is None or str(row.get(column, "")).strip() == "":
                row[column] = fill_value
                count += 1
        return f"Filled {count} missing value(s) in column '{column}' with {fill_value} (strategy: {strategy})."

    def _cmd_remove_duplicates(self, params: Dict) -> str:
        subset = params.get("subset")
        if isinstance(subset, str):
            subset = [subset]

        before = len(self._current_data)
        seen = set()
        unique = []
        for row in self._current_data:
            if subset:
                key = tuple(str(row.get(c, "")).strip().lower() for c in subset)
            else:
                key = tuple(str(v).strip().lower() for v in row.values())
            if key not in seen:
                seen.add(key)
                unique.append(row)
        self._current_data = unique
        removed = before - len(self._current_data)
        return f"Removed {removed} duplicate row(s). {len(self._current_data)} rows remaining."

    def _cmd_normalize_categories(self, params: Dict) -> str:
        column = params.get("column")
        mapping = params.get("mapping")

        if not column:
            return "Error: 'column' parameter is required."

        if not mapping or not isinstance(mapping, dict):
            return "Error: 'mapping' parameter is required (dict of old_value -> new_value)."

        count = 0
        for row in self._current_data:
            if column in row and row[column] is not None:
                val = str(row[column]).strip()
                # Check case-insensitive
                for old_val, new_val in mapping.items():
                    if val.lower() == str(old_val).lower():
                        if row[column] != new_val:
                            row[column] = new_val
                            count += 1
                        break
        return f"Normalized {count} value(s) in column '{column}'."

    def _cmd_fix_data_type(self, params: Dict) -> str:
        column = params.get("column")
        dtype = params.get("dtype", "str")

        if not column:
            return "Error: 'column' parameter is required."

        count = 0
        for row in self._current_data:
            if column not in row or row[column] is None:
                continue
            val = row[column]
            try:
                if dtype == "int":
                    new_val = int(float(str(val)))
                elif dtype == "float":
                    new_val = float(str(val))
                elif dtype == "str":
                    new_val = str(val)
                else:
                    continue

                if new_val != val:
                    row[column] = new_val
                    count += 1
            except (ValueError, TypeError):
                pass
        return f"Converted {count} value(s) in column '{column}' to {dtype}."

    def _cmd_remove_outliers(self, params: Dict) -> str:
        column = params.get("column")
        method = params.get("method", "iqr")
        threshold = float(params.get("threshold", 1.5))

        if not column:
            return "Error: 'column' parameter is required."

        values = []
        for row in self._current_data:
            if column in row and row[column] is not None:
                try:
                    values.append(float(str(row[column])))
                except (ValueError, TypeError):
                    pass

        if not values:
            return f"No numeric values found in column '{column}'."

        if method == "iqr":
            sorted_vals = sorted(values)
            q1_idx = len(sorted_vals) // 4
            q3_idx = 3 * len(sorted_vals) // 4
            q1 = sorted_vals[q1_idx]
            q3 = sorted_vals[q3_idx]
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
        elif method == "zscore":
            mean = sum(values) / len(values)
            std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
            if std == 0:
                return "Standard deviation is 0; no outliers to remove."
            lower = mean - threshold * std
            upper = mean + threshold * std
        elif method == "range":
            lower = float(params.get("min", float('-inf')))
            upper = float(params.get("max", float('inf')))
        else:
            return f"Unknown method: {method}. Use 'iqr', 'zscore', or 'range'."

        # Replace outliers with median instead of removing rows
        median_val = sorted(values)[len(values) // 2]
        count = 0
        for row in self._current_data:
            if column in row and row[column] is not None:
                try:
                    v = float(str(row[column]))
                    if v < lower or v > upper:
                        row[column] = median_val
                        count += 1
                except (ValueError, TypeError):
                    pass
        return f"Replaced {count} outlier(s) in column '{column}' with median ({median_val}). Range: [{lower:.2f}, {upper:.2f}]."

    def _cmd_drop_column(self, params: Dict) -> str:
        column = params.get("column")
        if not column:
            return "Error: 'column' parameter is required."
        count = 0
        for row in self._current_data:
            if column in row:
                del row[column]
                count += 1
        return f"Dropped column '{column}' from {count} row(s)."

    def _cmd_rename_column(self, params: Dict) -> str:
        column = params.get("column")
        new_name = params.get("new_name")
        if not column or not new_name:
            return "Error: 'column' and 'new_name' parameters are required."
        count = 0
        for row in self._current_data:
            if column in row:
                row[new_name] = row.pop(column)
                count += 1
        return f"Renamed column '{column}' to '{new_name}' in {count} row(s)."

    def _cmd_replace_values(self, params: Dict) -> str:
        column = params.get("column")
        mapping = params.get("mapping")

        if not column:
            return "Error: 'column' parameter is required."
        if not mapping or not isinstance(mapping, dict):
            return "Error: 'mapping' parameter is required (dict of old_value -> new_value)."

        count = 0
        for row in self._current_data:
            if column in row and row[column] is not None:
                val = str(row[column]).strip()
                for old_val, new_val in mapping.items():
                    if val.lower() == str(old_val).lower():
                        row[column] = new_val
                        count += 1
                        break
        return f"Replaced {count} value(s) in column '{column}'."
