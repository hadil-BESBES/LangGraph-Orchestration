---
name: python-quality
description: >-
  Use this skill when formatting Python code with black, linting with ruff
  (including Google-style docstrings and Args/Returns/Attributes/Raises I/O
  checks) via uv, both during development and before committing or running CI.
---

# Python Code Quality (`black` + `ruff`)

Keep Python code consistently formatted, free of unused imports or common bugs,
and documented with PEP 484 type annotations plus Google-style docstrings.

- **Formatter (`black`)**: Enforces uniform code formatting (default line length `88`).
- **Linter (`ruff`)**: Enforces style, imports, bugbears, and Google-style docstrings (`D` + `DOC` rules).

## 1. Recommended `pyproject.toml` Settings

```toml
[tool.black]
line-length = 88
target-version = ["py312"]

[tool.ruff]
line-length = 88
target-version = "py312"

[tool.ruff.lint]
preview = true
select = ["E", "F", "I", "UP", "B", "D", "DOC"]

[tool.ruff.lint.pydocstyle]
convention = "google"

[tool.ruff.lint.per-file-ignores]
"tests/*" = ["D", "DOC"]
```

## 2. Google-Style Docstrings (PEP 484 + `ruff` `D`/`DOC`)

Document every module, public class, method, property, and function using
Google-style docstrings (`"""..."""`) with PEP 484 type annotations on signatures.

- **Section order & capitalization:** Summary line, blank line, then `Args:`,
  `Returns:` (or `Yields:`), `Attributes:` (for classes/models/exceptions),
  `Raises:`, and `Note:` as needed.
- **Note on `self` / `cls`:** Do **not** include the `self` or `cls` parameter in
  the `Args:` section.
- **Properties (`D421`):** Write `@property` docstrings as a noun phrase (do not
  start with a verb like "Return..."), and include `Returns:` for the returned value.
- **Line length (`E501`):** Keep docstring lines within 88 characters.

### Function / Method Template

```python
def example_function(param1: int, param2: str) -> bool:
    """Example function with PEP 484 type annotations.

    Args:
        param1: The first parameter.
        param2: The second parameter.

    Returns:
        The return value. True for success, False otherwise.

    Raises:
        ValueError: If `param1` is negative or `param2` is empty.

    Note:
        Do not include the `self` or `cls` parameter in the ``Args`` section.
    """
    if param1 < 0 or not param2:
        raise ValueError("Invalid arguments provided.")
    return True
```

### Class / Exception Template (`Attributes:`)

```python
class ExampleError(Exception):
    """Exception raised when an example validation check fails.

    Attributes:
        msg (str): Human readable string describing the exception.
        code (int): Exception error code.

    Note:
        Do not include the `self` parameter in method ``Args`` sections.
    """

    def __init__(self, msg: str, code: int) -> None:
        """Initialize the exception with a message and numeric error code.

        Args:
            msg: Human readable string describing the exception.
            code: Exception error code.
        """
        super().__init__(msg)
        self.msg = msg
        self.code = code
```

### Key `ruff` Rules Enforced

- `D` (`pydocstyle`, Google convention): Enforces docstring presence, summary
  punctuation, blank lines, section formatting, and noun-phrase property docstrings (`D421`).
- `DOC201` / `DOC202`: Verifies `Returns:` matches functions that return values.
- `DOC402`: Verifies `Yields:` on generator functions.
- `DOC501` / `DOC502`: Verifies `Raises:` documents explicitly raised exceptions.

## 3. Check & Auto-Fix Workflow

Run [run_quality.sh](./scripts/run_quality.sh):

- Check only (used before PRs and in CI):
  ```bash
  bash .agents/skills/python-quality/scripts/run_quality.sh
  ```
- Auto-format and auto-fix lint issues:
  ```bash
  bash .agents/skills/python-quality/scripts/run_quality.sh --fix
  ```
