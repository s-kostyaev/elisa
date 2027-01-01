# Elisa

Elisa is an Emacs Lisp RAG package backed by SQLite, FTS5, and optional `sqlite-vss`.

## Sources of Truth

- Canonical user & API manual: [README.org](README.org) — inspect headings and targeted sections with `oq` rather than loading the whole file.
- Coding & naming rules: [docs/instructions.org](docs/instructions.org) (`elisa-` prefix, `ert` tests, simple readable Elisp).
- Implementation: [elisa.el](elisa.el).
- Deterministic no-LLM test suite: [test/elisa-test.el](test/elisa-test.el).

## Validation

- Run unit and invariant tests (temp DB only, never touches `~/.emacs.d/elisa/`): `make test`
- Byte-compile with warnings as errors: `make lint`
- Run full local check: `make check`
- Run `ast-grep` Elisp lint rules and rule tests: `make check-ast`

## Safety Notes

- Never open or modify a user's live `elisa-db-directory` in tests; always bind `elisa-db-directory` to a temporary directory and `elisa-db` to `nil`.
- Keep schema migrations in `elisa--init-db` atomic, idempotent, and lossless for existing `collections`, `data`, `data_embeddings`, `data_fts`, and `files` rows.
