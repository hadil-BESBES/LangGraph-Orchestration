---
name: python-oop-testing
description: >-
  Use this skill when designing Object-Oriented Python classes and methods,
  defining Pydantic v2 data models, or writing and running pytest unit tests.
---

# Python OOP, Pydantic v2 & `pytest` Testing

Follow these conventions when designing domain models, service classes, and unit tests.

## 1. Object-Oriented Design (OOP)

- Group related state and behavior into focused classes with clear responsibilities and concise docstrings.
- Use explicit Python type hints on `__init__` and every method signature.
- Inject external dependencies (such as AI/LLM clients, HTTP clients, or file loaders) via `__init__` rather than instantiating them inside methods, so unit tests can pass lightweight fakes or mocks.

## 2. Pydantic v2 Models

- Inherit from `pydantic.BaseModel` for all structured inputs, outputs, and configuration objects.
- Use `Field(...)` for constraints (e.g., `ge=0, le=100`, `min_length=1`) and `@field_validator` for custom validation rules.
- Parse JSON responses cleanly with `Model.model_validate_json(raw_text)` and pass validated model instances—not untyped dicts—between classes.

## 3. Unit Testing with `pytest`

- Place tests in `tests/test_<module>.py`.
- Use `@pytest.fixture` for reusable sample data and `unittest.mock` / `monkeypatch` so unit tests never require live network access or paid API keys.
- Cover both happy paths and validation error cases (`pytest.raises(ValidationError)`).
- Run the suite using [run_tests.sh](./scripts/run_tests.sh):
  ```bash
  bash .agents/skills/python-oop-testing/scripts/run_tests.sh
  ```
