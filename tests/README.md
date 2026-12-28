# Alloy's Tests

Run one file with `uv run pytest tests/test_isa.py`. Follow these rules when you change a test.

- **Keep reproducers.** Mark a test for a bug with one comment line above it and its decorators:

  ```python
  # Reproducer: <what broke, where> (<kernel, job or commit>)
  def test_...():
  ```

  Never delete a marked test.
- **Test a sample of rows.** Pass table rows through `helpers.sample(rows)`. It picks a fixed subset. Two commands
  check every row: `python -m alloy.isa validate` and `python -m alloy.targets.<target>.isa verify`.
- **Test each fact once.** Prefer a test that plants a bug and expects a failure. Do not add a test that only searches
  the generated text for the same fact.
- **Never skip.** Mark a test that needs a compiler, an ISA or an emulator (`conftest.NEEDS`). The test fails on a
  machine that lacks it. Deselect the mark there. `helpers.by_isa` marks the cases of a parametrized test.
