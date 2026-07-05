# Getting this repo onto GitHub

Everything is already structured as a proper installable Python package. You
just need to create the repo and push. Run these from the project folder
(`C:\AI\Claude\pca_tool`) in PowerShell or Git Bash.

## 1. Before your first push (one small edit)

In `pyproject.toml`, replace `CHANGEME` in the two GitHub URLs with your actual
GitHub username. (Optional but tidy.)

## 2. Initialize git and make the first commit

```bash
git init
git add .
git commit -m "Initial commit: PCA analysis tool"
git branch -M main
```

The `.gitignore` already excludes `__pycache__/`, `stress_tmp/`,
`test_output/`, `*.egg-info/`, and Word lock files, so those won't be
committed.

## 3. Create the GitHub repo and push

### Option A — GitHub CLI (fastest, if you have `gh` installed)

```bash
gh repo create pca-tool --public --source=. --remote=origin --push
```

That creates the repo and pushes in one step.

### Option B — Web + manual push

1. Go to https://github.com/new
2. Name it `pca-tool`, choose **Public**, and do **not** add a README,
   .gitignore, or license (you already have them). Click **Create**.
3. Copy the commands GitHub shows under "…or push an existing repository",
   which look like:

```bash
git remote add origin https://github.com/YOUR_USERNAME/pca-tool.git
git push -u origin main
```

## 4. Verify it looks right

- The repo homepage renders `README.md` with install/usage instructions.
- `src/pca_tool/` shows the package; `tests/` shows `test_core.py`.
- Confirm a fresh clone installs and tests pass:

```bash
git clone https://github.com/YOUR_USERNAME/pca-tool.git
cd pca-tool
python -m pip install -e ".[dev]"
pytest
```

## Optional polish that impresses reviewers

- **CI badge / GitHub Actions**: add `.github/workflows/ci.yml` that runs
  `pytest` on push. Signals you know CI. (Ask and I'll generate it.)
- **A screenshot in the README**: `docs/preview_labels.png` is a GUI preview —
  embed it near the top with `![GUI preview](docs/preview_labels.png)`.
- **Pin the repo** on your GitHub profile so employers see it first.

## Note on PyPI

Publishing to PyPI (so anyone can `pip install pca-tool`) is intentionally
skipped — it adds release/maintenance overhead and signals little extra to an
employer versus a clean, installable GitHub repo. If you later want it, the
package already builds: `python -m build` then `twine upload dist/*`.
