EMACS ?= emacs
ELPA_DIR ?= $(HOME)/.emacs.d/elpa
ELLAMA_DIR ?= $(HOME)/elisp/ellama

LOAD_PATH_EXPR = (progn \
  (when (file-directory-p "$(ELPA_DIR)") \
    (let ((default-directory "$(ELPA_DIR)")) \
      (normal-top-level-add-subdirs-to-load-path))) \
  (when (file-directory-p "$(ELLAMA_DIR)") \
    (add-to-list (quote load-path) "$(ELLAMA_DIR)")) \
  (add-to-list (quote load-path) default-directory))

.PHONY: lint test check check-ast

lint:
	$(EMACS) -Q -batch \
		--eval '$(LOAD_PATH_EXPR)' \
		--eval '(setq byte-compile-error-on-warn t)' \
		-f batch-byte-compile elisa.el
	rm -f elisa.elc

test:
	$(EMACS) -Q -batch \
		--eval '$(LOAD_PATH_EXPR)' \
		-l ert \
		-l test/elisa-test.el \
		-f ert-run-tests-batch-and-exit

check-ast:
	./scripts/ensure-ast-grep-grammars.sh --langs elisp
	ast-grep test --custom-languages allow --skip-snapshot-tests
	ast-grep scan --custom-languages allow --report-style medium .

check: lint test
