"""
Pydantic models for the Data Cleaning Environment.

Action: The agent sends a cleaning command (e.g., fix_date_format, remove_duplicates, etc.)
Observation: The agent sees the current state of the dataset + feedback
State: Full internal state of the environment
"""

from typing import Any, Dict, List, Optional
from pydantic import Field
from openenv.core.env_server.types import Action, Observation, State


class DataCleaningAction(Action):
    """An action the agent can take to clean the dataset.

    The agent specifies a command and the target column(s)/parameters.
    Available commands:
      - fix_date_format: Standardize dates to YYYY-MM-DD. Params: column
      - fix_phone_format: Standardize phone numbers to (XXX) XXX-XXXX. Params: column
      - fix_capitalization: Title-case a column. Params: column
      - trim_whitespace: Remove leading/trailing whitespace. Params: column
      - fill_missing: Fill missing values. Params: column, strategy (mean|median|mode|value), value (if strategy=value)
      - remove_duplicates: Remove duplicate rows. Params: subset (list of columns, optional)
      - normalize_categories: Map inconsistent category values to standard ones. Params: column, mapping (dict)
      - fix_data_type: Convert column to correct type. Params: column, dtype (int|float|str|date)
      - remove_outliers: Remove rows with outlier values. Params: column, method (iqr|zscore), threshold (float)
      - drop_column: Drop an irrelevant column. Params: column
      - rename_column: Rename a column. Params: column, new_name
      - replace_values: Replace specific values in a column. Params: column, mapping (dict)
    """
    command: str = Field(..., description="The cleaning command to execute")
    params: Dict[str, Any] = Field(default_factory=dict, description="Parameters for the command")


class DataCleaningObservation(Observation):
    """What the agent sees after taking an action.

    Includes the current dataset preview, column info, data quality metrics,
    and feedback on the last action taken.
    """
    task_description: str = Field(default="", description="Description of the current cleaning task")
    dataset_preview: str = Field(default="", description="String representation of the current dataset (first 10 rows)")
    column_info: List[Dict[str, Any]] = Field(default_factory=list, description="Info about each column: name, dtype, nulls, unique values")
    row_count: int = Field(default=0, description="Number of rows in current dataset")
    data_quality_score: float = Field(default=0.0, description="Current quality score 0.0-1.0")
    action_feedback: str = Field(default="", description="Feedback on the last action taken")
    available_commands: List[str] = Field(default_factory=list, description="List of available cleaning commands")
    issues_detected: List[str] = Field(default_factory=list, description="List of detected data quality issues")


class DataCleaningState(State):
    """Full internal state of the data cleaning environment."""
    task_name: str = Field(default="")
    current_data: List[Dict[str, Any]] = Field(default_factory=list, description="Current dataset as list of dicts")
    target_data: List[Dict[str, Any]] = Field(default_factory=list, description="Target clean dataset")
    actions_taken: List[str] = Field(default_factory=list)
    current_score: float = Field(default=0.0)
    max_steps: int = Field(default=20)
