# Contributing

## Branches

`main` always passes CI. Work happens on short-lived branches named after their module:
`feat/data`, `fix/volume-holes`, `docs/readme`. Every branch merges through a pull request with a
merge commit, so a branch opened on top of another one still merges cleanly.

## Commits

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(estimation): integrate food height over the support surface
```

## Checks

Install the development tools and run the same checks as CI:

```bash
pip install -r requirements-dev.txt -e .
pre-commit install
ruff check .
ruff format --check .
pytest
```

Unit tests replace every model with a fake, so they run without a GPU.

## Vocabulary

Use the terms defined in [GLOSSARY.md](GLOSSARY.md) in code and documentation.

## Documentation

Write in plain English and state what was measured. Each kind of content has one home:

| Content | Home |
|---|---|
| What the project does and how to use it | [README.md](README.md) |
| A reported number | [docs/results.md](docs/results.md), with the commands in [docs/experiments.md](docs/experiments.md) |
| A decision and the measurements behind it | A new record in [docs/adr](docs/adr/README.md), added to its index |
| A user-visible change | `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) |
| A new term | [GLOSSARY.md](GLOSSARY.md) |

## Experiments

Make every choice on validation or calibration data. Score a test split only after the choices are fixed, and add each use to the table in [docs/results.md](docs/results.md#how-the-test-data-was-used).

## Releases

Versions follow [Semantic Versioning](https://semver.org/). A release branch, `chore/release-X.Y.Z`,
moves the `[Unreleased]` entries in [CHANGELOG.md](CHANGELOG.md) under the new version and sets the
same version in `pyproject.toml` and `src/weighealthy/__init__.py`. After it merges, the merge
commit on `main` is tagged `vX.Y.Z`.
