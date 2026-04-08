---
title: Data Cleaning Environment
emoji: 🧹
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
tags:
  - openenv
---

# Data Cleaning Environment

A real-world OpenEnv RL environment for training AI agents to clean messy datasets. Data cleaning is one of the most time-consuming tasks in data science — this environment lets agents learn to identify and fix data quality issues through interactive step-by-step cleaning.

## Motivation

Data scientists spend **60-80% of their time** cleaning and preparing data. This environment simulates that process: an agent receives a dirty dataset and must issue cleaning commands to transform it into a target clean state. The environment provides rich partial rewards based on cell-level similarity to the ground truth, making it ideal for RL training.

## Action Space

The agent sends a `DataCleaningAction` with:
- `command` (str): The cleaning operation to perform
- `params` (dict): Parameters for the command

### Available Commands

| Command | Description | Required Params |
|---------|-------------|-----------------|
| `trim_whitespace` | Remove leading/trailing whitespace | `column` (optional, all if omitted) |
| `fix_capitalization` | Standardize text casing | `column`, `style` (title/upper/lower) |
| `fix_date_format` | Standardize to YYYY-MM-DD | `column` |
| `fix_phone_format` | Standardize to (XXX) XXX-XXXX | `column` |
| `fill_missing` | Fill null values | `column`, `strategy` (mean/median/mode/value), `value` |
| `remove_duplicates` | Remove duplicate rows | `subset` (list of columns, optional) |
| `normalize_categories` | Map inconsistent values | `column`, `mapping` (dict) |
| `fix_data_type` | Convert column type | `column`, `dtype` (int/float/str) |
| `remove_outliers` | Fix outlier values | `column`, `method` (iqr/zscore/range), `threshold` |
| `replace_values` | Replace specific values | `column`, `mapping` (dict) |
| `drop_column` | Remove a column | `column` |
| `rename_column` | Rename a column | `column`, `new_name` |

## Observation Space

The agent receives a `DataCleaningObservation` containing:
- `task_description`: What needs to be cleaned
- `dataset_preview`: Current dataset (first 10 rows as text)
- `column_info`: List of column metadata (name, dtype, null count, unique values, samples)
- `row_count`: Number of rows
- `data_quality_score`: Current similarity to target (0.0–1.0)
- `action_feedback`: Result of the last action
- `issues_detected`: Automatically detected data quality issues
- `available_commands`: List of valid commands
- `done`: Whether the episode is finished
- `reward`: Reward for the last action

## Tasks

### Task 1: `fix_formatting` (Easy)
Fix formatting issues in a contacts dataset: whitespace, capitalization, date formats, phone number formats.
- **Max steps**: 15
- **Key skills**: Basic string operations

### Task 2: `dedup_normalize` (Medium)
Clean a product catalog by removing duplicates and normalizing inconsistent categorical values (categories, statuses, regions).
- **Max steps**: 20
- **Key skills**: Deduplication, category normalization

### Task 3: `full_pipeline` (Hard)
Full data cleaning pipeline on a messy employee dataset: missing values, type errors, outliers, duplicates, inconsistent categories, formatting issues — all in one.
- **Max steps**: 30
- **Key skills**: All cleaning operations, strategic ordering

## Reward Design

- **Incremental reward**: Each action's reward = improvement in cell-level similarity score
- **Penalty**: -0.05 for invalid or unknown commands
- **Completion bonus**: +0.1 for reaching a perfect score (1.0)
- **Score range**: Quality score is always in [0.0, 1.0]

## Setup & Usage

### Prerequisites
- Python 3.10+
- Docker

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server
PYTHONPATH=. uvicorn server.app:app --host 0.0.0.0 --port 8000

# Run inference (in another terminal)
export HF_TOKEN=your_token_here
PYTHONPATH=. python inference.py
```

### Docker

```bash
docker build -t data-cleaning-env .
docker run -p 8000:8000 data-cleaning-env
```

### Deploy to Hugging Face Spaces

```bash
openenv push --repo-id your-username/data-cleaning-env
```

## Baseline Scores

| Task | Difficulty | Baseline Score |
|------|-----------|---------------|
| fix_formatting | Easy | ~0.85 |
| dedup_normalize | Medium | ~0.70 |
| full_pipeline | Hard | ~0.55 |

Scores measured with Qwen2.5-72B-Instruct via Hugging Face Router.
