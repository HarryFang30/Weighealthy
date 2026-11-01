# Contributing

## Branches

`main` always passes CI. Work happens on short-lived branches named after their module:
`feat/data`, `fix/volume-holes`, `docs/readme`. Every branch merges through a pull request.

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
