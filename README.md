# ShopLearn — Lab 08

ShopLearn trains the inventory learner from Lab 07, saves its state, and continues in a later process. It also evaluates a saved policy and compares order-up-to sweep, value iteration and Q-learning. The supplied shop is synthetic. No API key or GPU is needed.

## Setup from a fresh clone

Use Python 3.12. The commands below run from the repository root.

```sh
git clone https://github.com/Yernur-git/lab-08-AI-course.git
cd lab-08-AI-course
python -m venv .venv
```

On Windows Command Prompt, activate with:

```bat
.venv\Scripts\activate.bat
```

On PowerShell, use `.\.venv\Scripts\Activate.ps1`. If script activation is unavailable, run `.\.venv\Scripts\python.exe` instead of `python` in the following commands. On macOS or Linux, activate with `source .venv/bin/activate` (use `python3.12` to create the environment if needed).

```sh
python -m pip install -r requirements.txt
python -m pytest -q
mkdir checkpoints
python -m shoplearn train --fee 200 --days 137 --seed 3 --out checkpoints/first.checkpoint.json
python -m shoplearn train --fee 200 --days 163 --seed 3 --resume checkpoints/first.checkpoint.json --out checkpoints/resumed.checkpoint.json
python -m shoplearn evaluate checkpoints/resumed.checkpoint.json
```

Dependencies and their transitive dependencies are pinned in `requirements.txt`. The package runs directly from the repository root; no editable installation is needed. Checkpoint directories must already exist.

## Commands

```text
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                        [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

For training, fee and seed are non-negative integers; days is a positive integer. Days means additional days in this session. Alpha is in (0, 1], half-life is positive (including `inf`), and epsilon is in [0, 1]. Defaults are alpha 0.5, half-life 50 and epsilon 0.2. Gamma is always 0.95. NaN is rejected.

On resume, fee and seed must match the saved values. Omitted learning settings come from the checkpoint. Explicit learning settings must match too. `--out` may be the same file as `--resume`.

Training prints one JSON summary containing `days_trained` and the output path. Evaluation prints exactly one JSON object containing `days_trained`, `fee`, `seed`, `score`, `optimum`, `regret`, `policy` and `q_sha256`. The policy contains one order for each stock level, with ties choosing the smaller order. Scores are exact expected discounted returns from the supplied starting stock. Regret is optimum minus score.

Comparison uses the supplied `compare_strategies` and prints one JSON object with `fee`, `days`, `n_seeds`, `optimum` and `routes`. Q-learning receives the requested days, seeds are 0 through K-1, and K must be at least 2. The sweep uses its supplied default budget. Route timing fields vary between runs.

```sh
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Check that training remembers

The example above trained in two sessions. Compare it with a single session:

```sh
python -m shoplearn train --fee 200 --days 300 --seed 3 --out checkpoints/whole.checkpoint.json
python -m shoplearn evaluate checkpoints/whole.checkpoint.json
python -m shoplearn evaluate checkpoints/resumed.checkpoint.json
```

The evaluations, including `q_sha256`, must match. The tests also compare Q bytes directly, inspect both random generators and the visit counts, and check that resume only steps through the additional days.

Checkpoints use versioned JSON with a SHA-256 checksum. Illegal Q entries are stored as JSON null and restored to negative infinity. Loading validates the settings, tables and environment state. Writing uses a temporary file and atomic replacement. A checksum detects accidental damage; it does not authenticate a file against a malicious editor.

Missing or damaged files, unsupported versions, invalid arguments and mismatched resume settings return a non-zero exit code and an error on stderr without a traceback. They do not create or overwrite the requested output. Existing files also survive a failed replacement. Run `python -m shoplearn --help` for help.

## Repository layout and tests

- `lab08_core.py`: unchanged supplied shop, model, scoring, drivers and checks.
- `shoplearn/learners.py`: the three functions from Lab 07.
- `shoplearn/training.py`: learner state, new-day loop and evaluation.
- `shoplearn/checkpoint.py`: checkpoint encoding, validation and atomic storage.
- `shoplearn/__main__.py`: arguments and command dispatch.
- `tests/`: algorithm checks, reference-loop equivalence, resume, storage and command-line tests.
- `.github/workflows/tests.yml`: Python 3.12 tests on Windows and Linux on every push and pull request.
- `DESIGN.md`: storage decisions, failures and AI-use declaration.

Run all tests with `python -m pytest -q`. Virtual environments, caches and the `checkpoints/` directory are ignored by git.
