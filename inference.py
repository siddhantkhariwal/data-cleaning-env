"""
Inference Script for Data Cleaning Environment
================================================
Runs an LLM agent against the Data Cleaning environment across all 3 tasks.

MANDATORY ENV VARS:
  API_BASE_URL   - API endpoint for the LLM (default: HF router)
  MODEL_NAME     - Model identifier (default: Qwen/Qwen2.5-72B-Instruct)
  HF_TOKEN       - Hugging Face API token (required)

STDOUT FORMAT:
  [START] task=<task_name> env=<benchmark> model=<model_name>
  [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>
"""

import asyncio
import json
import os
import textwrap
from typing import Any, Dict, List, Optional

from openai import OpenAI

from data_cleaning_env import DataCleaningAction, DataCleaningEnv

# Environment variables
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
IMAGE_NAME = os.getenv("IMAGE_NAME")

BENCHMARK = "data_cleaning_env"
TASKS = ["fix_formatting", "dedup_normalize", "full_pipeline"]
MAX_STEPS_MAP = {"fix_formatting": 15, "dedup_normalize": 20, "full_pipeline": 30}
TEMPERATURE = 0.3
MAX_TOKENS = 1024


SYSTEM_PROMPT = textwrap.dedent("""
You are a data cleaning agent. You interact with a Data Cleaning environment by issuing cleaning commands.

Each turn, you receive:
- The current dataset preview
- Column info (types, null counts, unique values)
- Detected data quality issues
- Your current quality score (0.0-1.0, where 1.0 = perfectly clean)
- Feedback from your last action

You must respond with a JSON object containing:
- "command": one of the available cleaning commands
- "params": a dictionary of parameters for that command

Available commands:
- fix_date_format: Standardize dates to YYYY-MM-DD. Params: {"column": "col_name"}
- fix_phone_format: Standardize phones to (XXX) XXX-XXXX. Params: {"column": "col_name"}
- fix_capitalization: Title-case values. Params: {"column": "col_name", "style": "title"|"upper"|"lower"}
- trim_whitespace: Remove extra whitespace. Params: {"column": "col_name"} or {} for all columns
- fill_missing: Fill nulls. Params: {"column": "col_name", "strategy": "mean"|"median"|"mode"|"value", "value": ...}
- remove_duplicates: Remove dups. Params: {"subset": ["col1", "col2"]} or {} for all columns
- normalize_categories: Standardize categories. Params: {"column": "col_name", "mapping": {"old": "new", ...}}
- fix_data_type: Convert types. Params: {"column": "col_name", "dtype": "int"|"float"|"str"}
- remove_outliers: Fix outliers. Params: {"column": "col_name", "method": "iqr"|"zscore"|"range", "threshold": 1.5, "min": ..., "max": ...}
- replace_values: Replace specific values. Params: {"column": "col_name", "mapping": {"old": "new", ...}}

IMPORTANT:
- Respond ONLY with a valid JSON object, no extra text.
- Analyze the issues and fix them systematically.
- Start with the most impactful fixes first.
- Example response: {"command": "trim_whitespace", "params": {"column": "name"}}
""").strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}", flush=True)


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}", flush=True)


def build_user_prompt(obs_data: Dict[str, Any], step: int, history: List[str]) -> str:
    history_block = "\n".join(history[-5:]) if history else "None"
    return textwrap.dedent(f"""
Step {step}:
Task: {obs_data.get('task_description', '')}

Current Dataset ({obs_data.get('row_count', 0)} rows):
{obs_data.get('dataset_preview', '')}

Column Info:
{json.dumps(obs_data.get('column_info', []), indent=2)}

Detected Issues:
{chr(10).join('- ' + issue for issue in obs_data.get('issues_detected', []))}

Current Quality Score: {obs_data.get('data_quality_score', 0.0):.4f}
Last Action Feedback: {obs_data.get('action_feedback', '')}

Recent History:
{history_block}

Respond with a JSON cleaning command to fix the most impactful issue.
    """).strip()


def get_model_action(client: OpenAI, obs_data: Dict[str, Any], step: int, history: List[str]) -> Dict[str, Any]:
    user_prompt = build_user_prompt(obs_data, step, history)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        # Extract JSON from response (handle markdown code blocks)
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        return json.loads(text)
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return {"command": "trim_whitespace", "params": {}}


async def run_task(client: OpenAI, task_name: str) -> None:
    max_steps = MAX_STEPS_MAP.get(task_name, 20)
    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    env = None
    try:
        if IMAGE_NAME:
            env = await DataCleaningEnv.from_docker_image(IMAGE_NAME)
        else:
            env = DataCleaningEnv(base_url="http://localhost:8000")

        result = await env.reset(task_name=task_name)
        obs = result.observation

        obs_data = {
            "task_description": obs.task_description,
            "dataset_preview": obs.dataset_preview,
            "column_info": obs.column_info,
            "row_count": obs.row_count,
            "data_quality_score": obs.data_quality_score,
            "action_feedback": obs.action_feedback,
            "available_commands": obs.available_commands,
            "issues_detected": obs.issues_detected,
        }

        for step in range(1, max_steps + 1):
            if result.done:
                break

            action_dict = get_model_action(client, obs_data, step, history)
            command = action_dict.get("command", "trim_whitespace")
            params = action_dict.get("params", {})

            action = DataCleaningAction(command=command, params=params)
            result = await env.step(action)
            obs = result.observation

            reward = result.reward or 0.0
            done = result.done
            error = None

            rewards.append(reward)
            steps_taken = step

            action_str = f"{command}({json.dumps(params)})"
            log_step(step=step, action=action_str, reward=reward, done=done, error=error)

            obs_data = {
                "task_description": obs.task_description,
                "dataset_preview": obs.dataset_preview,
                "column_info": obs.column_info,
                "row_count": obs.row_count,
                "data_quality_score": obs.data_quality_score,
                "action_feedback": obs.action_feedback,
                "available_commands": obs.available_commands,
                "issues_detected": obs.issues_detected,
            }

            history.append(f"Step {step}: {action_str} -> reward {reward:+.2f}, score {obs.data_quality_score:.4f}")

            if done:
                break

        score = obs_data.get("data_quality_score", 0.01)
        # Clamp strictly within (0, 1) — never exactly 0.0 or 1.0
        score = min(max(score, 0.01), 0.99)
        success = score >= 0.5

    except Exception as exc:
        print(f"[DEBUG] Task {task_name} error: {exc}", flush=True)
    finally:
        if env:
            try:
                await env.close()
            except Exception as e:
                print(f"[DEBUG] env.close() error: {e}", flush=True)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


async def main() -> None:
    if not API_KEY:
        raise ValueError("HF_TOKEN environment variable is required")

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    for task_name in TASKS:
        await run_task(client, task_name)


if __name__ == "__main__":
    asyncio.run(main())
