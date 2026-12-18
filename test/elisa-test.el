;;; elisa-test.el --- Deterministic ERT tests for elisa -*- lexical-binding: t -*-

;; Copyright (C) 2026 Free Software Foundation, Inc.
;; Package-Requires: ((emacs "29.2") (ellama "0.11.2") (llm "0.18.1") (async "1.9.8") (plz "0.9"))

;;; Commentary:
;;
;; No-LLM invariant tests for `elisa'.  All tests operate exclusively on
;; isolated temporary directories and never touch `user-emacs-directory' or
;; live user databases.

;;; Code:

(require 'ert)
(require 'cl-lib)
(require 'elisa)

(defmacro elisa-test--with-temp-db (&rest body)
  "Run BODY against an isolated temporary SQLite database and workspace."
  (declare (indent 0))
  `(let* ((temp-root (make-temp-file "elisa-test-" t))
          (elisa-db-directory (file-name-concat temp-root "db"))
          (elisa-sqlite-vector-path (file-name-concat temp-root "no-vector.so"))
          (elisa-sqlite-vss-path (file-name-concat temp-root "no-vss.so"))
          (elisa-db nil)
          (elisa-force-sync t)
          (elisa-enabled-collections nil))
     (unwind-protect
         (progn ,@body)
       (when elisa-db
         (ignore-errors (sqlite-close elisa-db))
         (setq elisa-db nil))
       (when (file-directory-p temp-root)
         (delete-directory temp-root t)))))

(ert-deftest elisa-test-require-performs-no-io ()
  "Loading `elisa' must not eagerly open `elisa-db' or hit the network."
  (should-not elisa-db))

(ert-deftest elisa-test-legacy-files-migration-is-lossless ()
  "Legacy `files(path UNIQUE, hash)' migrates atomically without losing rows."
  (elisa-test--with-temp-db
    (make-directory elisa-db-directory t)
    (let* ((db-path (file-name-concat elisa-db-directory "elisa.sqlite"))
           (raw (sqlite-open db-path)))
      (unwind-protect
          (progn
            ;; Build exact legacy schema before running `elisa--init-db'.
            (sqlite-execute raw "CREATE TABLE collections (name text unique);")
            (sqlite-execute raw "CREATE TABLE kinds (name text unique);")
            (sqlite-execute raw "INSERT INTO kinds (name) VALUES ('web'), ('file'), ('info');")
            (sqlite-execute raw "CREATE TABLE files (path text unique, hash text);")
            (sqlite-execute raw "CREATE TABLE data (kind_id INTEGER, collection_id INTEGER, path text, hash text, data text);")
            (sqlite-execute raw "CREATE VIRTUAL TABLE data_fts using fts5(data);")
            (sqlite-execute raw "INSERT INTO collections (name) VALUES ('col-a'), ('col-b');")
            (sqlite-execute raw "INSERT INTO data (kind_id, collection_id, path, hash, data) VALUES (2, 1, '/tmp/a.org', 'ch1', 'chunk one');")
            (sqlite-execute raw "INSERT INTO data (kind_id, collection_id, path, hash, data) VALUES (2, 2, '/tmp/a.org', 'ch1', 'chunk one');")
            (sqlite-execute raw "INSERT INTO data_fts (rowid, data) VALUES (1, 'chunk one'), (2, 'chunk one');")
            (sqlite-execute raw "INSERT INTO files (path, hash) VALUES ('/tmp/a.org', 'fh1'), ('/tmp/orphan.org', 'fh-orphan');"))
        (sqlite-close raw)))
    ;; Opening via `elisa--db' runs migration once; a second init is idempotent.
    (let ((db (elisa--db)))
      (elisa--init-db db)
      (should (elisa--files-has-collection-id-p db))
      ;; Existing collections, data, and data_fts are 100% preserved.
      (should (= 2 (caar (sqlite-select db "SELECT count(*) FROM collections;"))))
      (should (= 2 (caar (sqlite-select db "SELECT count(*) FROM data;"))))
      (should (= 2 (caar (sqlite-select db "SELECT count(*) FROM data_fts;"))))
      ;; Migrated file hash is associated with both collections, and orphan row
      ;; is preserved under collection_id = 0 without data loss.
      (should (equal '((1 "/tmp/a.org" "fh1")
                       (2 "/tmp/a.org" "fh1")
                       (0 "/tmp/orphan.org" "fh-orphan"))
                     (sqlite-select
                      db
                      "SELECT collection_id, path, hash FROM files ORDER BY path, collection_id;"))))))

(ert-deftest elisa-test-parse-file-lifecycle-and-multi-collection-parity ()
  "Verify add, multi-collection, edit, empty, delete, re-add, and remove-collection."
  (elisa-test--with-temp-db
    (let* ((dir-a (file-name-concat temp-root "dir-a"))
           (file-1 (file-name-concat dir-a "note.txt"))
           (col-b "named-collection"))
      (make-directory dir-a t)
      (with-temp-file file-1
        (insert "Alpha paragraph about Emacs.\n\nBeta paragraph about SQLite.\n"))
      (cl-letf (((symbol-function 'elisa-embeddings)
                 (lambda (chunks)
                   (mapcar (lambda (_) [1.0 0.0]) chunks))))
        ;; 1. Index directory collection A.
        (elisa-parse-directory dir-a)
        (let* ((db (elisa--db))
               (col-a-id (elisa--require-collection-id db (expand-file-name dir-a)))
               (col-b-id (elisa--ensure-collection db col-b)))
          (should (> (caar (sqlite-select
                            db "SELECT count(*) FROM data WHERE collection_id = ?;"
                            (list col-a-id)))
                     0))
          ;; 2. Add the SAME file to named collection B; must NOT skip due to col A's hash.
          (elisa-parse-file col-b-id file-1)
          (should (= (caar (sqlite-select
                            db "SELECT count(*) FROM data WHERE collection_id = ?;"
                            (list col-a-id)))
                     (caar (sqlite-select
                            db "SELECT count(*) FROM data WHERE collection_id = ?;"
                            (list col-b-id)))))
          ;; 3. Edit file-1 and re-index col A only; col B rows must remain untouched.
          (let ((col-b-rows-before
                 (sqlite-select
                  db "SELECT data FROM data WHERE collection_id = ? ORDER BY rowid;"
                  (list col-b-id))))
            (with-temp-file file-1
              (insert "Updated gamma text only.\n"))
            (elisa-parse-file col-a-id file-1)
            (should (equal '(("Updated gamma text only.\n"))
                           (sqlite-select
                            db "SELECT data FROM data WHERE collection_id = ?;"
                            (list col-a-id))))
            (should (equal col-b-rows-before
                           (sqlite-select
                            db "SELECT data FROM data WHERE collection_id = ? ORDER BY rowid;"
                            (list col-b-id)))))
          ;; 4. Empty file-1 and re-index col A; stale chunks must be deleted.
          (with-temp-file file-1 (insert ""))
          (elisa-parse-file col-a-id file-1)
          (should (= 0 (caar (sqlite-select
                              db "SELECT count(*) FROM data WHERE collection_id = ?;"
                              (list col-a-id)))))
          (should (= (caar (sqlite-select db "SELECT count(*) FROM data;"))
                     (caar (sqlite-select db "SELECT count(*) FROM data_fts;"))))
          ;; 5. Restore original text, re-index, delete file, re-parse dir, recreate same text.
          (with-temp-file file-1 (insert "Restored identical text.\n"))
          (elisa-parse-directory dir-a)
          (should (= 1 (caar (sqlite-select
                              db "SELECT count(*) FROM data WHERE collection_id = ?;"
                              (list col-a-id)))))
          (delete-file file-1)
          (elisa-parse-directory dir-a)
          (should (= 0 (caar (sqlite-select
                              db "SELECT count(*) FROM data WHERE collection_id = ?;"
                              (list col-a-id)))))
          (should (= 0 (caar (sqlite-select
                              db "SELECT count(*) FROM files WHERE collection_id = ?;"
                              (list col-a-id)))))
          ;; Recreate with identical content: must re-index because files row was cleaned.
          (with-temp-file file-1 (insert "Restored identical text.\n"))
          (elisa-parse-directory dir-a)
          (should (= 1 (caar (sqlite-select
                              db "SELECT count(*) FROM data WHERE collection_id = ?;"
                              (list col-a-id)))))
          ;; 6. Remove named (non-directory) collection B: cleans files, data, fts, collections.
          (elisa-remove-collection col-b)
          (should (= 0 (caar (sqlite-select
                              db "SELECT count(*) FROM files WHERE collection_id = ?;"
                              (list col-b-id)))))
          (should (= 0 (caar (sqlite-select
                              db "SELECT count(*) FROM data WHERE collection_id = ?;"
                              (list col-b-id)))))
          (should (= (caar (sqlite-select db "SELECT count(*) FROM data;"))
                     (caar (sqlite-select db "SELECT count(*) FROM data_fts;")))))))))

(ert-deftest elisa-test-transactional-embedding-failure-leaves-no-orphans ()
  "An embedding failure during ingestion must not leave orphaned `data' rows."
  (elisa-test--with-temp-db
    (let* ((file-1 (file-name-concat temp-root "fail.txt"))
           (db (elisa--db))
           (col-id (elisa--ensure-collection db "fail-col")))
      (with-temp-file file-1
        (insert "First paragraph.\n\nSecond paragraph.\n"))
      (cl-letf (((symbol-function 'elisa--table-exists-p)
                 (lambda (conn name)
                   (or (string= name "data_embeddings")
                       (not (null (sqlite-select
                                   conn
                                   "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?;"
                                   (list name)))))))
                ((symbol-function 'elisa-embeddings)
                 (lambda (_chunks) (error "embedding provider offline"))))
        (should-error (elisa-parse-file col-id file-1))
        (should (= 0 (caar (sqlite-select db "SELECT count(*) FROM data;"))))
        (should (= 0 (caar (sqlite-select db "SELECT count(*) FROM data_fts;"))))
        (should (= 0 (caar (sqlite-select db "SELECT count(*) FROM files;"))))))))

(ert-deftest elisa-test-sql-special-characters-and-empty-fts ()
  "Parameterized SQL preserves quotes and backslashes; empty FTS never crashes."
  (elisa-test--with-temp-db
    (let* ((db (elisa--db))
           (col-name "O'Reilly's C:\\Notes")
           (col-id (elisa--ensure-collection db col-name))
           (file-1 (file-name-concat temp-root "tricky's.txt"))
           (content "Path is C:\\Users\\test\\file and O'Reilly's book."))
      (with-temp-file file-1
        (insert content))
      (cl-letf (((symbol-function 'elisa-embeddings)
                 (lambda (chunks) (mapcar (lambda (_) [1.0 0.0]) chunks))))
        (elisa-parse-file col-id file-1)
        (let ((stored (caar (sqlite-select
                             db "SELECT data FROM data WHERE collection_id = ?;"
                             (list col-id)))))
          (should (string= stored content)))
        ;; FTS search works on normal text.
        (let* ((q (elisa--find-similar "Reilly" (list col-name)))
               (rows (elisa--retrieve-ids q "Reilly")))
          (should (= 1 (length rows))))
        ;; Punctuation-only query must NOT throw FTS5 `MATCH ''` syntax error.
        (should-not (elisa--find-similar "!!! ??? ---" (list col-name)))))))

(ert-deftest elisa-test-unknown-collection-signals-contract-error ()
  "Unknown collections raise a domain-classified contract error listing options."
  (elisa-test--with-temp-db
    (elisa-create-empty-collection "alpha")
    (let ((err (should-error (elisa-remove-collection "does-not-exist"))))
      (should (string-match-p "Elisa \\[contract\\]" (error-message-string err)))
      (should (string-match-p "alpha" (error-message-string err))))))

(ert-deftest elisa-test-enable-all-collections-no-duplicates ()
  "Enabling all collections is idempotent and does not duplicate entries."
  (elisa-test--with-temp-db
    (elisa-create-empty-collection "one")
    (elisa-create-empty-collection "two")
    (setq elisa-enabled-collections '("one"))
    (elisa-enable-all-collections)
    (should (equal '("one" "two") (sort (copy-sequence elisa-enabled-collections) #'string<)))
    (elisa-enable-all-collections)
    (should (= 2 (length elisa-enabled-collections)))))

(ert-deftest elisa-test-web-pages-limit-is-exact ()
  "Web search must parse at most `elisa-web-pages-limit' pages (no off-by-one)."
  (elisa-test--with-temp-db
    (let ((elisa-web-pages-limit 2)
          (seen nil))
      (cl-letf (((symbol-function 'elisa-web-search-function) #'identity)
                ((symbol-function 'elisa--parse-web-page)
                 (lambda (_col url) (push url seen))))
        (let ((elisa-web-search-function
               (lambda (_prompt) '("https://a.test" "https://b.test" "https://c.test" "https://d.test"))))
          (elisa--web-search "query" "col")))
      (should (= 2 (length seen))))))

(ert-deftest elisa-test-research-advance-state-queue-and-budgets ()
  "State machine preserves remaining questions, processed history, and budgets."
  (let ((elisa-research-max-steps 5)
        (elisa-research-max-questions-per-topic 3))
    ;; 1. No new open questions must NOT drop remaining queued questions.
    (let* ((init '(:theme "T"
                   :topics ((:topic "A" :questions ("q1" "q2") :answered-count 0)
                            (:topic "B" :questions nil :answered-count 0))
                   :processed-questions nil
                   :step-count 0))
           (res1 (elisa--research-advance-state init nil (lambda (_ _ qs) qs) #'string=))
           (s1 (plist-get res1 :state)))
      (should (eq 'continue (plist-get res1 :action)))
      (should-not (plist-get res1 :completed-topic))
      (should (equal '("q2") (plist-get (car (plist-get s1 :topics)) :questions)))
      (should (equal '("q1") (plist-get s1 :processed-questions)))
      ;; 2. Finishing last question in topic A transitions to next-topic B.
      (let* ((res2 (elisa--research-advance-state s1 '("q1") (lambda (_ _ qs) qs) #'string=))
             (s2 (plist-get res2 :state)))
        (should (eq 'next-topic (plist-get res2 :action)))
        (should (equal "A" (plist-get res2 :completed-topic)))
        (should (equal "B" (plist-get (car (plist-get s2 :topics)) :topic)))
        (should (equal '("q2" "q1") (plist-get s2 :processed-questions)))))
    ;; 3. Topic question budget terminates runaway follow-up generation.
    (let* ((elisa-research-max-questions-per-topic 1)
           (init '(:theme "T"
                   :topics ((:topic "A" :questions ("q1") :answered-count 0))
                   :processed-questions nil
                   :step-count 0))
           (res (elisa--research-advance-state init '("q2" "q3") (lambda (_ _ qs) qs) #'string=)))
      (should (eq 'done (plist-get res :action)))
      (should (equal "A" (plist-get res :completed-topic))))
    ;; 4. Global step budget caps total loop iterations.
    (let* ((elisa-research-max-steps 1)
           (init '(:theme "T"
                   :topics ((:topic "A" :questions ("q1" "q2") :answered-count 0))
                   :processed-questions nil
                   :step-count 0))
           (res (elisa--research-advance-state init nil (lambda (_ _ qs) qs) #'string=)))
      (should (eq 'budget-exceeded (plist-get res :action))))))

(ert-deftest elisa-test-research-report-path-containment-and-headless-write ()
  "Adversarial LLM theme/topic names are sanitized and written headlessly."
  (elisa-test--with-temp-db
    (let* ((root (expand-file-name (file-name-concat elisa-db-directory "research")))
           (path (elisa--write-research-report "../../etc" "CI/CD ../secret" "* Report\n")))
      (should (file-exists-p path))
      (should (file-in-directory-p (file-truename path) (file-truename root)))
      (should-not (get-file-buffer path))
      (with-temp-buffer
        (insert-file-contents path)
        (should (string= "* Report\n" (buffer-string)))))))

(ert-deftest elisa-test-async-config-injection-parity ()
  "Every `elisa-*' defcustom must match `elisa--async-include-regexp'."
  (let ((missing nil))
    (mapatoms
     (lambda (sym)
       (when (and (custom-variable-p sym)
                  (string-prefix-p "elisa-" (symbol-name sym)))
         (let ((name (symbol-name sym)))
           (unless (and (string-match-p elisa--async-include-regexp name)
                        (not (string-match-p elisa--async-exclude-regexp name)))
             (push sym missing))))))
    (should-not missing)))

(ert-deftest elisa-test-recalculate-embeddings-cleans-empty-fts ()
  "Recalculating embeddings deletes empty rows from both `data' and `data_fts'."
  (elisa-test--with-temp-db
    (let* ((db (elisa--db))
           (col-id (elisa--ensure-collection db "c1"))
           (kind-id (elisa--kind-id db "file")))
      (elisa--with-transaction db
        (elisa--insert-chunk db kind-id col-id "/tmp/a" "h1" "" nil)
        (elisa--insert-chunk db kind-id col-id "/tmp/b" "h2" "valid chunk" nil))
      (cl-letf (((symbol-function 'elisa-embeddings)
                 (lambda (chunks) (mapcar (lambda (_) [1.0 0.0]) chunks))))
        (elisa-recalculate-embeddings))
      (should (= 1 (caar (sqlite-select db "SELECT count(*) FROM data;"))))
      (should (= 1 (caar (sqlite-select db "SELECT count(*) FROM data_fts;")))))))

(provide 'elisa-test)
;;; elisa-test.el ends here
