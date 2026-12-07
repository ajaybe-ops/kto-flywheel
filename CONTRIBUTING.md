# Contributing

Thanks for taking the time to improve this project.

## Development setup

```bash
git clone https://github.com/ajaybe-ops/kto-flywheel.git
cd kto-flywheel
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before opening a pull request

Run the same checks as CI:

```bash
ruff check kto tests
ruff format --check kto tests
pytest -q
```

## What belongs in a change

- **Loss or math changes** must come with a hand-computable test in
  `tests/test_kto.py`. State the expected value in the test, not just the
  shape.
- **Data-contract changes** must keep the sample schema exactly
  `{"prompt", "completion", "label"}`. Paired chosen/rejected data, reward
  scores, and integer labels are out of scope by design.
- **Flywheel changes** must preserve the one-label-per-prompt rule. A round
  must never train on two labels for the same prompt.
- **New dependencies** need a short justification in the pull request. The
  core training path intentionally depends only on PyTorch, Transformers,
  Tokenizers, and PEFT.

## Style

- Ruff handles linting and formatting; do not hand-format around it.
- Keep public functions typed.
- Prefer small, pure helpers for anything that can be unit-tested without a
  model.

## Reporting bugs

Use the bug report issue template and include:

- Python / PyTorch / Transformers versions;
- the command you ran;
- the full traceback;
- whether the problem reproduces with `python -m kto.cli demo --force-sft`.

## License

By contributing you agree that your contribution is licensed under the MIT
License in this repository.
