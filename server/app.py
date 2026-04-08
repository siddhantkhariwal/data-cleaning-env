"""FastAPI app for the Data Cleaning Environment."""

import uvicorn
from openenv.core.env_server.http_server import create_app
from data_cleaning_env.models import DataCleaningAction, DataCleaningObservation
from data_cleaning_env.server.data_cleaning_environment import DataCleaningEnvironment

app = create_app(
    DataCleaningEnvironment,
    DataCleaningAction,
    DataCleaningObservation,
    env_name="data_cleaning_env",
    max_concurrent_envs=4,
)


def main():
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
