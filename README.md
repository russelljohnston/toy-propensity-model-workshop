# Toy Propensity Model

This is a small, script-based machine learning example for an interactive data
science training session. It shows how a long notebook can be split into a
cleaner project structure while still using plain Python functions that are easy
to read and test.

The business example is a synthetic customer propensity model for a financial
services or insurance campaign, such as pension consolidation or protection
product outreach. All data is fake and generated locally.

## Project Structure

```text
toy_propensity_model/
  README.md
  requirements.txt
  data/
    .gitkeep
  src/
    __init__.py
    data.py        # creates fake customer data
    features.py    # turns raw columns into model-ready features
    model.py       # trains a Random Forest model
    evaluate.py    # calculates simple model metrics
    train.py       # runnable end-to-end training script
  tests/
    test_features.py
```

Each file has one small job. This makes the code easier to discuss, reuse, and
test than a single long notebook cell sequence.

The feature engineering file is also split into small functions, such as
`add_income_band` and `add_engagement_per_product`. That makes each feature easy
to test on its own and gives Codex a smaller, safer part of the code to modify
during a workshop exercise.

## Install Dependencies

From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Training

From the `src` directory:

```bash
cd src
python train.py
```

This import style mirrors a simple Databricks workshop setup where notebook
users add the source folder to the Python path and import functions directly,
for example `from data import create_mock_customer_data`.

## Run Tests

From this directory:

```bash
PYTHONPATH=src pytest
```

## Unit Test Coverage

Coverage shows which lines of the source code are exercised when the tests run.
It is a useful guide when deciding where to add tests, especially when moving
logic out of notebooks and into reusable Python functions.

High coverage does not automatically mean the tests are good. A test can run a
line of code without checking the right behaviour, so coverage should be used
alongside clear, meaningful assertions.

Run tests with coverage:

```bash
PYTHONPATH=src pytest --cov=src
```

Run tests with a more detailed terminal report:

```bash
PYTHONPATH=src pytest --cov=src --cov-report=term-missing
```

How to read the report:

- `Stmts` is the number of executable lines in a file.
- `Miss` is the number of executable lines that tests did not run.
- `Cover` is the percentage of executable lines covered by tests.
- Missing line numbers show exactly which lines were not exercised.

## Code Quality and Linting

Ruff is a fast tool for checking code quality and consistency. It can catch
simple mistakes before runtime, such as unused imports, syntax issues, and import
ordering problems.

Ruff is not a replacement for unit tests. Ruff checks the shape and consistency
of the code, while pytest checks that the behaviour still works.

In a Databricks notebook, shell commands can be run from cells with `!`.

Install Ruff:

```bash
!pip install ruff
```

Run lint checks:

```bash
!ruff check .
```

Automatically fix simple issues:

```bash
!ruff check . --fix
```

Format code:

```bash
!ruff format .
```

Run unit tests afterwards:

```bash
!PYTHONPATH=src pytest
```

Recommended workflow:

1. Ruff checks code quality.
2. Codex helps explain and refactor code.
3. Pytest validates behaviour still works.

## Suggested Interactive Session Flow

1. Start with the problem: predicting likely campaign response using synthetic customer data.
2. Inspect the mock data in `src/data.py`.
3. Walk through feature engineering in `src/features.py`.
4. Train the Random Forest model in `src/model.py`.
5. Evaluate the model using `src/evaluate.py`.
6. Ask Codex to write another unit test.
7. Ask Codex to refactor or improve one function.

## Prompts To Try In Codex

- "Write a unit test for the income banding logic"
- "Add a test that checks there are no missing values after feature engineering"
- "Explain what this feature engineering function does"
- "Suggest one improvement to the model evaluation"
