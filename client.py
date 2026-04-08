"""Client for the Data Cleaning Environment."""

from typing import Any, Dict
from openenv.core import EnvClient, State
from openenv.core.client_types import StepResult
from data_cleaning_env.models import DataCleaningAction, DataCleaningObservation, DataCleaningState


class DataCleaningEnv(EnvClient[DataCleaningAction, DataCleaningObservation, DataCleaningState]):
    """Client for interacting with the Data Cleaning environment."""

    def _step_payload(self, action: DataCleaningAction) -> Dict[str, Any]:
        return {
            "command": action.command,
            "params": action.params,
        }

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[DataCleaningObservation]:
        return StepResult(
            observation=DataCleaningObservation(**payload.get("observation", payload)),
            reward=payload.get("reward", payload.get("observation", {}).get("reward", 0.0)),
            done=payload.get("done", payload.get("observation", {}).get("done", False)),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> DataCleaningState:
        return DataCleaningState(**payload)
