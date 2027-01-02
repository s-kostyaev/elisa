;;; elisa.el --- Emacs Lisp Information System Assistant -*- lexical-binding: t -*-

;; Copyright (C) 2024-2027 Free Software Foundation, Inc.

;; Author: Sergey Kostyaev <sskostyaev@gmail.com>
;; URL: http://github.com/s-kostyaev/elisa
;; Keywords: help local tools
;; Package-Requires: ((emacs "29.2") (ellama "0.11.2") (llm "0.18.1") (async "1.9.8") (plz "0.9"))
;; Version: 1.2.1
;; SPDX-License-Identifier: GPL-3.0-or-later
;; Created: 18th Feb 2024

;; This file is free software; you can redistribute it and/or modify
;; it under the terms of the GNU General Public License as published by
;; the Free Software Foundation; either version 3, or (at your option)
;; any later version.

;; This file is distributed in the hope that it will be useful,
;; but WITHOUT ANY WARRANTY; without even the implied warranty of
;; MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
;; GNU General Public License for more details.

;; You should have received a copy of the GNU General Public License
;; along with GNU Emacs.  If not, see <http://www.gnu.org/licenses/>.

;;; Commentary:
;;
;; NOTE: ELISA is deprecated and no longer maintained.  The package
;; stays available so existing setups keep working, and no new
;; features or fixes are planned.  For an actively maintained
;; replacement, pair `ellama' (https://github.com/s-kostyaev/ellama)
;; with `sandwalk' / `swq' (https://github.com/s-kostyaev/sandwalk)
;; for web search, local files, PDFs, and multi-step research, and
;; `texiq' (https://github.com/s-kostyaev/texiq) for GNU Info manuals.
;;
;; ELISA (Emacs Lisp Information System Assistant) is a system
;; designed to generate informative answers to user queries using a
;; Retrieval Augmented Generation (RAG) approach.  RAG combines the
;; capabilities of Large Language Models (LLMs) with Information
;; Retrieval (IR) techniques to enhance the accuracy and relevance of
;; generated responses.
;;
;; ELISA addresses limitations inherent in purely LLM-based systems by:
;;
;; - Leveraging External Knowledge: Unlike LLMs trained on a fixed
;; dataset, ELISA can access and process information from external
;; knowledge sources, expanding its knowledge base beyond its initial
;; training data.
;;
;; - Reducing Computational Requirements: Instead of
;; retraining the entire LLM for new information, ELISA focuses on
;; retrieving relevant data, minimizing computational resources
;; required for query processing.
;;
;; - Minimizing Hallucinations: By grounding responses in factual
;; data retrieved from external sources, ELISA aims to reduce the
;; likelihood of generating incorrect or nonsensical information
;; (hallucinations) often associated with LLMs.
;;
;; The following sections will detail the key components and processes
;; involved in ELISA's operation: parsing, retrieval, augmentation,
;; and generation.
;;
;; Parsing.
;;
;; Simple solution is split text document into chunks by length with
;; overlap and save it to storage.  In ELISA we use more advanced
;; solution.  Instead of split by length we split text by semantic
;; distances between parts of text document.  To store this chunks we
;; use sqlite database.
;;
;; Retrieving.
;;
;; Simple solution is to extract top K chunks by semantic similarity
;; from storage.  To improve quality we use more robust solution.
;;
;; Before going to storage we let LLM rewrite user query to make it
;; context agnostic.  For example, user ask LLM about llamas, LLM
;; answer.  Then user ask "where it lives?".  If we try to search for
;; this query we barely find something useful.  But LLM can rewrite it
;; to something like "where llamas lives?" and we will find useful
;; information.
;;
;; Instead of use simple semantic similarity search only we use hybrid
;; search.  It means that ELISA search relevant chunks by semantic
;; similarity and by full text search and then combine results.
;;
;; To improve relevance even more instead of use top K results from
;; hybrid search user can enable reranker.  Reranker is a service that
;; gives user query, top N chunks and feed it to reranker model.  This
;; model gives pairs of text: user query and text chunk and return
;; number that means relevance.  Service collect this results and sort
;; it by relevance.  Also if reranker enabled ELISA filter out
;; irrelevant results.
;;
;; Augmentation.
;;
;; ELISA gets text retrieved in previous step and put it into context.
;; This context later will be sent to LLM together with user query.
;;
;; Generation.
;;
;; To improve generation quality to user query will be added
;; instructions to LLM how to answer.  We let LLM ability to say "not
;; enough data" instead of hallucinations.  LLM generates answer based
;; on context, instructions and user query.

;;; Code:
(require 'cl-lib)
(require 'ellama)
(require 'ellama-context nil t)
(require 'llm)
(require 'llm-provider-utils)
(require 'info)
(require 'async)
(require 'dom)
(require 'shr)
(require 'plz)
(require 'json)
(require 'sqlite)

(declare-function sqlite-load-extension "sqlite.c" (db file))
(declare-function make-llm-ollama "llm-ollama")

(defgroup elisa nil
  "RAG implementation for `ellama'."
  :group 'tools)

(defcustom elisa-embeddings-provider (progn (require 'llm-ollama)
					    (make-llm-ollama
					     :embedding-model "nomic-embed-text"))
  "Embeddings provider to generate embeddings."
  :type '(sexp :validate llm-standard-provider-p))

(defcustom elisa-chat-provider (progn (require 'llm-ollama)
				      (make-llm-ollama
				       :chat-model "sskostyaev/openchat:8k-rag"
				       :embedding-model "nomic-embed-text"))
  "Chat provider."
  :type '(sexp :validate llm-standard-provider-p))

(defcustom elisa-db-directory (file-truename
			       (file-name-concat
				user-emacs-directory "elisa"))
  "Directory for elisa database."
  :type 'directory)

(defcustom elisa-limit 5
  "Count quotes to pass into llm context for answer."
  :type 'natnum)

(defcustom elisa-find-executable find-program
  "Path to find executable."
  :type 'string)

(defcustom elisa-tar-executable "tar"
  "Path to tar executable."
  :type 'string)

(defcustom elisa-sqlite-vss-version "v0.1.2"
  "Sqlite VSS version."
  :type 'string)

(defcustom elisa-sqlite-vss-path nil
  "Path to sqlite-vss extension."
  :type 'file)

(defcustom elisa-sqlite-vector-path nil
  "Path to sqlite-vector extension."
  :type 'file)

(defcustom elisa-semantic-split-function #'elisa-split-by-paragraph
  "Function for semantic text split."
  :type 'function)

(defcustom elisa-prompt-rewriting-enabled t
  "Enable prompt rewriting for better retrieving."
  :type 'boolean)

(defcustom elisa-chat-prompt-template
  "Answer user query based on context above. \
If you can answer it partially do it. \
Provide list of open questions if any. \
Say \"not enough data\" if you can't answer user \
query based on provided context. User query:
%s"
  "Chat prompt template.
Contains instructions to LLM to be more focused on data in
context, be able to say \"I don't know\" etc. User query will be
inserted at the end and all this result prompt will be sent to
LLM together with context."
  :type 'string)

(defcustom elisa-research-question-prompt-template
  "<INSTRUCTIONS>
You are professional search agent. \
Answer question based on context above. \
If you can answer it partially do it. \
Provide list of open questions if any. \
Say \"not enough data\" if you can't answer user \
query based on provided context.
 </INSTRUCTIONS>
<THEME>
%s
</THEME>
<TOPIC>
%s
</TOPIC>
<QUESTION>
%s
</QUESTION>"
  "Research prompt template.
Contains instructions to LLM to be more focused on data in
context, be able to say \"I don't know\" etc."
  :type 'string)

(defcustom elisa-research-question-filter-template
  "<INSTRUCTIONS>
Keep a focused list of research questions. Rate each question on
relevance and importance from 0 (not relevant/important) to 10 (very
relevant/important), based on the current theme and topic.
 </INSTRUCTIONS>
<THEME>
%s
</THEME>
<TOPIC>
%s
</TOPIC>
<QUESTIONS>
%s
</QUESTIONS>"
  "Research question filter prompt template."
  :type 'string)

(defcustom elisa-research-focus-percent 80
  "Research Focus Percent.
Value ranges from 0 to 100 to configure the level of research focus.
A value of 0 indicates an infinitely broad research scope, while a value
of 100 signifies highly focused research on the most relevant and
important questions."
  :type 'integer)

(defcustom elisa-rewrite-prompt-template
  "<INSTRUCTIONS>
You are professional search agent. With given context and user
prompt you need to create new prompt for search **IN THE SAME
LANGUAGE AS ORIGINAL USER PROMPT**. It should be concise and
useful without additional context. Response with prompt only. You
should replace all words like 'this' or 'it' to its values to
make search successful. If user prompt contains question your
prompt should also be in form of question.
 </INSTRUCTIONS>
<EXAMPLE>
 - What is pony?
 - Pony is ...
 - How to buy it?

How to buy a pony?
</EXAMPLE>
<USER_PROMPT>
%s
</USER_PROMPT>"
  "Prompt template for prompt rewriting."
  :type 'string)

(defcustom elisa-research-context-queries-generator-template
  "<INSTRUCTIONS>
Generate a list of search queries to gather context for research on
provided topic. Each query should be a simple question or phrase
targeting specific aspects like definitions, key concepts. Break
complex topics into smaller parts focusing on fundamental concepts.
Use straightforward language. Don't rush into topic, you need to help
to find definitions and basic concepst only. Generate 1 to 3 queries.
</INSTRUCTIONS>
<TOPIC>
%s
</TOPIC>"
  "Prompt template for queries generation to gather context for research."
  :type 'string)

(defcustom elisa-research-topics-generator-template
  "<INSTRUCTIONS>
You are professional researcher. User will provide you a theme
for research. You need to generate list of topics for deeper
research and wider theme coverage.
</INSTRUCTIONS>
<THEME>
%s
</THEME>"
  "Prompt template for research topics generation."
  :type 'string)

(defcustom elisa-research-questions-generator-template
  "<INSTRUCTIONS>
You are professional researcher. User will provide you a theme
and a topic for research. You need to generate list of questions
for search to cover this topic. Focus on topic. DO NOT COVER OTHER TOPICS.
</INSTRUCTIONS>
<THEME>
%s
</THEME>
<TOPIC>
%s
</TOPIC>"
  "Prompt template for research questions generation."
  :type 'string)

(defcustom elisa-tika-url "http://localhost:9998/"
  "Apache tika url for file parsing."
  :type 'string)

(defcustom elisa-searxng-url "http://localhost:8080/"
  "Searxng url for web search.  Json format should be enabled for this instance."
  :type 'string)

(defcustom elisa-pandoc-executable "pandoc"
  "Path to pandoc (https://pandoc.org/) executable."
  :type 'string)

(defcustom elisa-webpage-extraction-function #'elisa-get-webpage-buffer
  "Function to get buffer with webpage content."
  :type 'function)

(defcustom elisa-complex-file-extraction-function #'elisa-parse-with-tika-buffer
  "Function to get buffer with complex file (like pdf, odt etc.) content."
  :type 'function)

(defcustom elisa-web-search-function #'elisa-search-duckduckgo
  "Function to search the web.
Function should get prompt and return list of urls."
  :type 'function)

(defcustom elisa-web-pages-limit 10
  "Limit of web pages to parse during web search."
  :type 'natnum)

(defcustom elisa-breakpoint-threshold-amount 0.4
  "Breakpoint threshold amount.
Increase it if you need decrease semantic split granularity."
  :type 'number)

(defcustom elisa-reranker-enabled nil
  "Enable reranker to improve retrieving quality.
Reranker is a service to improve answer quality by mesure
relevance of text chunks to user query and sort chunks by
relevance.  See https://github.com/s-kostyaev/reranker for more
details."
  :type 'boolean)

(defcustom elisa-reranker-url "http://127.0.0.1:8787/"
  "Reranker service url.
Reranker is a service to improve answer quality by mesure
relevance of text chunks to user query and sort chunks by
relevance.  See https://github.com/s-kostyaev/reranker for more
details."
  :type 'string)

(defcustom elisa-reranker-similarity-threshold 0
  "Reranker similarity threshold.
If set, all quotes with similarity less than threshold will be filtered out."
  :type 'number)

(defcustom elisa-reranker-limit 20
  "Number of quotes for send to reranker."
  :type 'integer)

(defcustom elisa-ignore-patterns-files '(".gitignore" ".ignore" ".rgignore")
  "Files with patterns to ignore during file parsing."
  :type '(repeat string))

(defcustom elisa-ignore-invisible-files t
  "Ignore invisible files and directories during file parsing."
  :type 'boolean)

(defcustom elisa-enabled-collections '("builtin manuals" "external manuals")
  "Enabled collections for elisa chat."
  :type '(repeat string))

(defcustom elisa-supported-complex-document-extensions '("doc" "dot" "ppt" "xls" "rtf" "docx" "pptx" "xlsx" "xlsm" "pdf" "epub" "msg" "odt" "odp" "ods" "odg" "docm")
  "Supported complex document file extensions."
  :type '(repeat string))

(defcustom elisa-supported-complex-document-mime-types '("application/x-ibooks+zip" "application/epub+zip" "application/x-mspublisher" "application/x-tika-msoffice" "application/vnd.ms-excel" "application/sldworks" "application/x-tika-msworks-spreadsheet" "application/vnd.ms-powerpoint" "application/x-tika-msoffice-embedded; format=ole10_native" "application/vnd.ms-project" "application/x-tika-ooxml-protected" "application/msword" "application/vnd.ms-outlook" "application/vnd.visio" "application/vnd.ms-excel.sheet.macroenabled.12" "application/vnd.ms-powerpoint.presentation.macroenabled.12" "application/vnd.openxmlformats-officedocument.spreadsheetml.template" "application/vnd.openxmlformats-officedocument.wordprocessingml.document" "application/vnd.openxmlformats-officedocument.presentationml.template" "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" "application/vnd.openxmlformats-officedocument.presentationml.presentation" "application/vnd.ms-excel.addin.macroenabled.12" "application/vnd.ms-word.document.macroenabled.12" "application/vnd.ms-excel.template.macroenabled.12" "application/vnd.openxmlformats-officedocument.wordprocessingml.template" "application/vnd.ms-powerpoint.slideshow.macroenabled.12" "application/vnd.ms-powerpoint.addin.macroenabled.12" "application/vnd.ms-word.template.macroenabled.12" "application/x-tika-ooxml" "application/vnd.openxmlformats-officedocument.presentationml.slideshow" "application/x-vnd.oasis.opendocument.graphics-template" "application/vnd.sun.xml.writer" "application/x-vnd.oasis.opendocument.text" "application/x-vnd.oasis.opendocument.text-web" "application/x-vnd.oasis.opendocument.spreadsheet-template" "application/vnd.oasis.opendocument.formula-template" "application/vnd.oasis.opendocument.presentation" "application/vnd.oasis.opendocument.image-template" "application/x-vnd.oasis.opendocument.graphics" "application/vnd.oasis.opendocument.chart-template" "application/vnd.oasis.opendocument.presentation-template" "application/x-vnd.oasis.opendocument.image-template" "application/vnd.oasis.opendocument.formula" "application/x-vnd.oasis.opendocument.image" "application/vnd.oasis.opendocument.spreadsheet-template" "application/x-vnd.oasis.opendocument.chart-template" "application/x-vnd.oasis.opendocument.formula" "application/vnd.oasis.opendocument.spreadsheet" "application/vnd.oasis.opendocument.text-web" "application/vnd.oasis.opendocument.text-template" "application/vnd.oasis.opendocument.text" "application/x-vnd.oasis.opendocument.formula-template" "application/x-vnd.oasis.opendocument.spreadsheet" "application/x-vnd.oasis.opendocument.chart" "application/vnd.oasis.opendocument.text-master" "application/x-vnd.oasis.opendocument.text-master" "application/x-vnd.oasis.opendocument.text-template" "application/vnd.oasis.opendocument.graphics" "application/vnd.oasis.opendocument.graphics-template" "application/x-vnd.oasis.opendocument.presentation" "application/vnd.oasis.opendocument.image" "application/x-vnd.oasis.opendocument.presentation-template" "application/vnd.oasis.opendocument.chart" "application/pdf" "application/rtf" "application/x-fictionbook+xml")
  "Supported complex document mime types."
  :type '(repeat string))

(defcustom elisa-batch-embeddings-enabled nil
  "Enable batch embeddings if supported."
  :type 'boolean)

(defcustom elisa-batch-size 300
  "Batch size to send to provider during batch embeddings calculation."
  :type 'integer)

(defcustom elisa-force-sync nil
  "Force synchronous execution."
  :type 'boolean)

(defcustom elisa-research-max-steps 50
  "Maximum number of research question steps before stopping automatically."
  :type 'natnum)

(defcustom elisa-research-max-questions-per-topic 10
  "Maximum number of questions answered per research topic."
  :type 'natnum)

(defun elisa--fail (domain message next-action)
  "Signal a domain-classified error for DOMAIN with MESSAGE and NEXT-ACTION."
  (error "Elisa [%s]: %s  Next action: %s" domain message next-action))

(defun elisa--canonical-path (path)
  "Return canonical form of local PATH, leaving URLs unchanged."
  (if (elisa-url-p path)
      path
    (let ((expanded (expand-file-name path)))
      (if (file-exists-p expanded)
	  (file-truename expanded)
	expanded))))

(defun elisa--path-candidates (path)
  "Return deduplicated path aliases for PATH to match legacy and canonical rows."
  (if (elisa-url-p path)
      (list path)
    (delete-dups (list (elisa--canonical-path path)
		       (expand-file-name path)
		       path))))

(defun elisa-get-mime-type (url)
  "Return mime type for URL, or nil if unavailable."
  (condition-case err
      (when-let* ((resp (plz 'head url :as 'response))
		  (content-type (alist-get 'content-type
					   (plz-response-headers resp))))
	(string-trim (car (split-string content-type ";"))))
    (error
     (message "[elisa:target] Failed to inspect MIME type for %s: %s"
	      url (error-message-string err))
     nil)))

(defun elisa-supported-complex-document-p (path)
  "Check if PATH contain supported complex document."
  (if (elisa-url-p path)
      (when-let* ((mime-type (elisa-get-mime-type path)))
	(cl-find mime-type
		 elisa-supported-complex-document-mime-types :test #'string=))
    (cl-find (file-name-extension path)
	     elisa-supported-complex-document-extensions :test #'string=)))

(defun elisa-sqlite-vss-download-url ()
  "Generate sqlite vss download url based on current system.
Sqlite vss is an extension to sqlite providing vector search
similarity support that used to retrieve relevant data from
database."
  (cond  ((eq system-type 'darwin)
	  (if (or (string-prefix-p "aarch64" system-configuration)
		  (string-prefix-p "arm" system-configuration))
	      (format
	       "https://github.com/asg017/sqlite-vss/releases/download/%s/sqlite-vss-%s-loadable-macos-aarch64.tar.gz"
	       elisa-sqlite-vss-version
	       elisa-sqlite-vss-version)
	    (format
	     "https://github.com/asg017/sqlite-vss/releases/download/%s/sqlite-vss-%s-loadable-macos-x86_64.tar.gz"
	     elisa-sqlite-vss-version
	     elisa-sqlite-vss-version)))
	 ((eq system-type 'gnu/linux)
	  (format
	   "https://github.com/asg017/sqlite-vss/releases/download/%s/sqlite-vss-%s-loadable-linux-x86_64.tar.gz"
	   elisa-sqlite-vss-version
	   elisa-sqlite-vss-version))
	 (t (user-error "Can't determine download url"))))

(defun elisa--vss-path ()
  "Path to vss sqlite extension."
  (or elisa-sqlite-vss-path
      (let* ((ext (if (eq system-type 'darwin) "dylib" "so"))
	     (file (format "vss0.%s" ext)))
	(file-name-concat elisa-db-directory file))))

(defun elisa--vector-path ()
  "Path to vector sqlite extension."
  (or elisa-sqlite-vector-path
      (let* ((ext (if (string-equal system-type 'darwin) "dylib" "so"))
	     (file (format "vector0.%s" ext)))
	(file-name-concat elisa-db-directory file))))

;;;###autoload
(defun elisa-download-sqlite-vss ()
  "Download sqlite vss."
  (interactive)
  (let ((file-name
	 (file-truename
	  (file-name-concat
	   elisa-db-directory
	   (format "sqlite-vss-%s.tar.gz" elisa-sqlite-vss-version))))
	(default-directory elisa-db-directory))
    (make-directory elisa-db-directory t)
    (url-copy-file (elisa-sqlite-vss-download-url) file-name t)
    (let ((tar (or (executable-find elisa-tar-executable)
		   (elisa--fail
		    "environment"
		    (format "Tar executable %S not found." elisa-tar-executable)
		    "Install tar or customize `elisa-tar-executable'."))))
      (unless (zerop (call-process tar nil nil nil "-xf" file-name))
	(elisa--fail
	 "environment"
	 (format "Failed to extract %s with %s." file-name tar)
	 "Check archive integrity and write permissions in `elisa-db-directory'.")))
    (delete-file file-name))
  (elisa--reopen-db))

(defun elisa-get-embedding-size ()
  "Get embedding size."
  (length (llm-embedding elisa-embeddings-provider "test")))

(defun elisa-embeddings-create-table-sql ()
  "Generate sql for create embeddings table."
  "DROP TABLE IF EXISTS elisa_embeddings;")

(defun elisa-data-embeddings-create-table-sql ()
  "Generate sql for create data embeddings table."
  (format "CREATE VIRTUAL TABLE IF NOT EXISTS data_embeddings USING vss0(embedding(%d));"
	  (elisa-get-embedding-size)))

(defun elisa-data-embeddings-drop-table-sql ()
  "Generate sql for drop data embeddings table."
  "DROP TABLE IF EXISTS data_embeddings;")

(defun elisa-data-fts-create-table-sql ()
  "Generate sql for create full text search table."
  "CREATE VIRTUAL TABLE IF NOT EXISTS data_fts USING FTS5(data);")

(defun elisa-info-create-table-sql ()
  "Generate sql for create info table."
  "DROP TABLE IF EXISTS info;")

(defun elisa-collections-create-table-sql ()
  "Generate sql for create collections table."
  "CREATE TABLE IF NOT EXISTS collections (name TEXT UNIQUE);")

(defun elisa-kinds-create-table-sql ()
  "Generate sql for create kinds table."
  "CREATE TABLE IF NOT EXISTS kinds (name TEXT UNIQUE);")

(defun elisa-fill-kinds-sql ()
  "Generate sql for fill kinds table."
  "INSERT INTO KINDS (name) VALUES ('web'), ('file'), ('info') ON CONFLICT DO NOTHING;")

(defun elisa-files-create-table-sql ()
  "Generate sql for create files table."
  "CREATE TABLE IF NOT EXISTS files (
collection_id INTEGER,
path TEXT,
hash TEXT,
UNIQUE(collection_id, path)
);")

(defun elisa-data-create-table-sql ()
  "Generate sql for create data table."
  "CREATE TABLE IF NOT EXISTS data (
kind_id INTEGER,
collection_id INTEGER,
path TEXT,
hash TEXT,
data TEXT,
FOREIGN KEY(kind_id) REFERENCES kinds(rowid),
FOREIGN KEY(collection_id) REFERENCES collections(rowid)
);")

(defun elisa--table-exists-p (db name)
  "Return non-nil if table NAME exists in DB."
  (not (null (sqlite-select
	      db
	      "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?;"
	      (list name)))))

(defun elisa--files-has-collection-id-p (db)
  "Return non-nil if `files' table in DB has a `collection_id' column."
  (cl-some (lambda (row)
	     (string= (nth 1 row) "collection_id"))
	   (sqlite-select db "PRAGMA table_info(files);")))

(defmacro elisa--with-transaction (db &rest body)
  "Execute BODY inside a single SQLite transaction on DB.
Avoids the Emacs 29.2 `with-sqlite-transaction' double-evaluation bug."
  (declare (indent 1) (debug t))
  (let ((db-sym (make-symbol "db"))
	(ok-sym (make-symbol "ok")))
    `(let ((,db-sym ,db)
	   (,ok-sym nil))
       (sqlite-transaction ,db-sym)
       (unwind-protect
	   (prog1
	       (progn ,@body)
	     (sqlite-commit ,db-sym)
	     (setq ,ok-sym t))
	 (unless ,ok-sym
	   (sqlite-rollback ,db-sym))))))

(defun elisa--migrate-files-table (db)
  "Migrate legacy `files' table in DB to include `collection_id' losslessly."
  (when (and (elisa--table-exists-p db "files")
	     (not (elisa--files-has-collection-id-p db)))
    (elisa--with-transaction db
      (sqlite-execute db "DROP TABLE IF EXISTS files_new;")
      (sqlite-execute
       db
       "CREATE TABLE files_new (
collection_id INTEGER,
path TEXT,
hash TEXT,
UNIQUE(collection_id, path)
);")
      (when (elisa--table-exists-p db "data")
	(sqlite-execute
	 db
	 "INSERT OR IGNORE INTO files_new (collection_id, path, hash)
SELECT DISTINCT d.collection_id, f.path, f.hash
FROM files AS f
JOIN data AS d ON d.path = f.path
WHERE d.collection_id IS NOT NULL;"))
      (sqlite-execute
       db
       "INSERT OR IGNORE INTO files_new (collection_id, path, hash)
SELECT 0, f.path, f.hash
FROM files AS f
WHERE NOT EXISTS (SELECT 1 FROM files_new AS n WHERE n.path = f.path);")
      (sqlite-execute db "DROP TABLE files;")
      (sqlite-execute db "ALTER TABLE files_new RENAME TO files;"))))

(defun elisa--vss-extensions-available-p ()
  "Return non-nil when both vector0 and vss0 extension files exist."
  (and (file-exists-p (elisa--vector-path))
       (file-exists-p (elisa--vss-path))))

(defun elisa--init-db (db)
  "Initialize elisa DB without altering existing user data."
  (sqlite-pragma db "PRAGMA journal_mode=WAL;")
  (sqlite-execute db (elisa-embeddings-create-table-sql))
  (sqlite-execute db (elisa-info-create-table-sql))
  (sqlite-execute db (elisa-collections-create-table-sql))
  (sqlite-execute db (elisa-kinds-create-table-sql))
  (sqlite-execute db (elisa-fill-kinds-sql))
  (sqlite-execute db (elisa-data-create-table-sql))
  (sqlite-execute db (elisa-files-create-table-sql))
  (elisa--migrate-files-table db)
  (sqlite-execute db (elisa-data-fts-create-table-sql))
  (cond
   ((not (fboundp 'sqlite-load-extension))
    (warn "Emacs was built without `sqlite-load-extension'; vector search is disabled"))
   ((not (elisa--vss-extensions-available-p))
    (warn "Missing sqlite-vss extensions (%s, %s); run M-x `elisa-download-sqlite-vss' to enable vector search"
	  (elisa--vector-path) (elisa--vss-path)))
   (t
    (sqlite-load-extension db (elisa--vector-path))
    (sqlite-load-extension db (elisa--vss-path))
    (unless (elisa--table-exists-p db "data_embeddings")
      (sqlite-execute db (elisa-data-embeddings-create-table-sql))))))

(defvar elisa-db nil
  "Active SQLite database connection for elisa.
Initialized lazily via `elisa--db' so loading `elisa' performs no I/O.")

(defun elisa--db ()
  "Return the active SQLite database connection, initializing it lazily."
  (or elisa-db
      (progn
	(make-directory elisa-db-directory t)
	(let ((db (sqlite-open (file-name-concat elisa-db-directory "elisa.sqlite"))))
	  (elisa--init-db db)
	  (setq elisa-db db)))))

(defun elisa--sql-placeholders (count)
  "Return SQL placeholder list with COUNT parameter slots."
  (format "(%s)" (mapconcat (lambda (_) "?") (make-list count nil) ", ")))

(defun elisa--ensure-collection (db name)
  "Ensure collection NAME exists in DB and return its rowid."
  (sqlite-execute
   db
   "INSERT INTO collections (name) VALUES (?) ON CONFLICT DO NOTHING;"
   (list name))
  (caar (sqlite-select
	 db
	 "SELECT rowid FROM collections WHERE name = ?;"
	 (list name))))

(defun elisa--require-collection-id (db name)
  "Return rowid for collection NAME in DB or signal a contract error."
  (or (caar (sqlite-select
	     db
	     "SELECT rowid FROM collections WHERE name = ?;"
	     (list name)))
      (let ((available (flatten-tree
			(sqlite-select db "SELECT name FROM collections ORDER BY name;"))))
	(elisa--fail
	 "contract"
	 (format "Unknown collection %S." name)
	 (if available
	     (format "Use one of existing collections: %s, or create it with `elisa-create-empty-collection'."
		     (mapconcat (lambda (c) (format "%S" c)) available ", "))
	   "Create a collection first with `elisa-create-empty-collection' or `elisa-parse-directory'.")))))

(defun elisa--kind-id (db name)
  "Return rowid for kind NAME in DB."
  (caar (sqlite-select
	 db
	 "SELECT rowid FROM kinds WHERE name = ?;"
	 (list name))))

(defun elisa--insert-chunk (db kind-id collection-id path hash text embedding)
  "Insert a chunk into DB tables and return its rowid.
Stores KIND-ID, COLLECTION-ID, PATH, HASH, TEXT, and optional EMBEDDING.
Caller should wrap multiple inserts in `with-sqlite-transaction'."
  (sqlite-execute
   db
   "INSERT INTO data(kind_id, collection_id, path, hash, data) VALUES (?, ?, ?, ?, ?);"
   (list kind-id collection-id path hash text))
  (let ((rowid (caar (sqlite-select db "SELECT last_insert_rowid();"))))
    (when (and rowid embedding (elisa--table-exists-p db "data_embeddings"))
      (sqlite-execute
       db
       "INSERT INTO data_embeddings(rowid, embedding) VALUES (?, vector_from_json(json(?)));"
       (list rowid (json-encode embedding))))
    (when rowid
      (sqlite-execute
       db
       "INSERT INTO data_fts(rowid, data) VALUES (?, ?);"
       (list rowid text)))
    rowid))

(defun elisa-vector-to-sqlite (data)
  "Convert DATA to sqlite vector representation."
  (format "vector_from_json(json('%s'))" (json-encode data)))

(defun elisa-sqlite-escape (string)
  "Escape single quotes and NUL bytes in STRING for sqlite."
  (let ((reps '(("'" . "''")
		("\0" . "\n"))))
    (replace-regexp-in-string
     (regexp-opt (mapcar #'car reps))
     (lambda (str) (alist-get str reps nil nil #'string=))
     string nil t)))

(defun elisa-sqlite-format-int-list (ids)
  "Convert list of integer IDS list to sqlite list representation."
  (format
   "(%s)"
   (mapconcat (lambda (id) (format "%d" id)) ids ", ")))

(defun elisa-sqlite-format-string-list (names)
  "Convert list of string NAMES list to sqlite list representation."
  (format
   "(%s)"
   (mapconcat (lambda (name)
		(format "'%s'"
			(elisa-sqlite-escape name)))
              names ", ")))

(defun elisa-avg (list)
  "Calculate arithmetic average value of LIST."
  (cl-loop for elem in list for count from 0
           summing elem into sum
           finally (return (/ sum (float count)))))

(defun elisa-std-dev (lst)
  "Calculate standart deviation value of LST."
  (let ((avg (elisa-avg lst))
	(len (length lst)))
    (sqrt (/ (cl-reduce
	      #'+
	      (mapcar
	       (lambda (x) (expt (- x avg) 2))
	       lst))
	     len))))

(defun elisa-calculate-threshold (k distances)
  "Calculate breakpoint threshold for DISTANCES based on K standard deviations."
  (+ (elisa-avg distances) (* k (elisa-std-dev distances))))

(defun elisa-string-empty-p (s)
  "Check if string S contain only spacing."
  (length= (string-trim s) 0))

(defun elisa-filter-strings (chunks)
  "Filter out empty CHUNKS."
  (cl-remove-if #'elisa-string-empty-p chunks))

(defun elisa--fix-unicode (text)
  "Convert non-unicode codepoints to unicode in TEXT."
  (if (multibyte-string-p text)
      text
    (concat (mapcar (lambda (ch)
		      (decode-char 'unicode ch))
		    text))))

(defun elisa-embeddings (chunks)
  "Calculate embeddings for CHUNKS.
Return list of vectors."
  (let ((encoded-chunks (mapcar #'elisa--fix-unicode chunks))
	(provider elisa-embeddings-provider))
    (if (and elisa-batch-embeddings-enabled
	     (member 'embeddings-batch (llm-capabilities provider)))
	(let ((batches (seq-partition encoded-chunks elisa-batch-size)))
	  (flatten-list (mapcar (lambda (batch) (llm-batch-embeddings provider (vconcat batch)))
				batches)))
      (mapcar (lambda (chunk) (llm-embedding provider chunk)) encoded-chunks))))

(defun elisa-parse-info-manual (name collection-name)
  "Parse info manual with NAME and save index to COLLECTION-NAME."
  (let ((db (elisa--db)))
    (with-temp-buffer
      (condition-case err
	  (info name (current-buffer))
	(error
	 (elisa--fail
	  "target"
	  (format "Unable to open Info manual %S: %s" name (error-message-string err))
	  "Check `Info-directory-list' or verify the manual name.")))
      (let ((collection-id (elisa--ensure-collection db collection-name))
	    (kind-id (elisa--kind-id db "info"))
	    (continue t)
	    (parsed-nodes nil))
	(while continue
	  (let* ((node-name (concat "(" (file-name-sans-extension
					 (file-name-nondirectory Info-current-file))
				    ") "
				    Info-current-node))
		 (chunks (elisa-filter-strings (elisa-split-semantically))))
	    (if (not (cl-find node-name parsed-nodes :test #'string-equal))
		(progn
		  (let ((new-items nil))
		    (dolist (text chunks)
		      (let ((hash (secure-hash 'sha256 text)))
			(unless (caar (sqlite-select
				       db
				       "SELECT rowid FROM data WHERE kind_id = ? AND collection_id = ? AND path = ? AND hash = ?;"
				       (list kind-id collection-id node-name hash)))
			  (push (cons hash text) new-items))))
		    (setq new-items (nreverse new-items))
		    (when new-items
		      (let* ((texts (mapcar #'cdr new-items))
			     (embeddings (when (elisa--table-exists-p db "data_embeddings")
					   (elisa-embeddings texts))))
			(elisa--with-transaction db
			  (cl-loop for item in new-items
				   for idx from 0
				   do (elisa--insert-chunk
				       db kind-id collection-id node-name
				       (car item) (cdr item)
				       (when embeddings (nth idx embeddings))))))))
		  (push node-name parsed-nodes)
		  (condition-case nil
		      (Info-forward-node)
		    (error
		     (setq continue nil))))
	      (setq continue nil))))))))

(defun elisa--find-similar (text collections)
  "Find similar to TEXT results in COLLECTIONS.
Return a query spec plist `(:sql SQL :params PARAMS)' or nil if no candidates."
  (when collections
    (let* ((db (elisa--db))
	   (col-placeholders (elisa--sql-placeholders (length collections)))
	   (rowids (flatten-tree
		    (sqlite-select
		     db
		     (format "SELECT rowid FROM data WHERE collection_id IN (SELECT rowid FROM collections WHERE name IN %s);"
			     col-placeholders)
		     collections))))
      (when rowids
	(let* ((id-list (elisa-sqlite-format-int-list rowids))
	       (fts-q (elisa-fts-query text))
	       (has-fts (not (string-empty-p fts-q)))
	       (has-vss (elisa--table-exists-p db "data_embeddings"))
	       (limit (elisa-get-limit)))
	  (cond
	   ((and has-vss has-fts)
	    (let ((vec-json (json-encode (llm-embedding elisa-embeddings-provider text))))
	      (list
	       :sql (format "WITH
vector_search AS (
  SELECT rowid, distance
  FROM data_embeddings
  WHERE vss_search(embedding, vector_from_json(json(?)))
  ORDER BY distance ASC
  LIMIT 40
),
semantic_search AS (
  SELECT rowid, RANK () OVER (ORDER BY distance ASC) AS rank
  FROM vector_search
  WHERE rowid IN %s
  ORDER BY distance ASC
  LIMIT 20
),
keyword_search AS (
  SELECT rowid, RANK () OVER (ORDER BY bm25(data_fts) ASC) AS rank
  FROM data_fts
  WHERE rowid IN %s AND data_fts MATCH ?
  ORDER BY bm25(data_fts) ASC
  LIMIT 20
),
hybrid_search AS (
SELECT
  COALESCE(semantic_search.rowid, keyword_search.rowid) AS rowid,
  COALESCE(1.0 / (60 + semantic_search.rank), 0.0) +
  COALESCE(1.0 / (60 + keyword_search.rank), 0.0) AS score
FROM semantic_search
FULL OUTER JOIN keyword_search ON semantic_search.rowid = keyword_search.rowid
ORDER BY score DESC
LIMIT ?
)
SELECT hybrid_search.rowid FROM hybrid_search;"
			    id-list id-list)
	       :params (list vec-json fts-q limit))))
	   (has-vss
	    (let ((vec-json (json-encode (llm-embedding elisa-embeddings-provider text))))
	      (list
	       :sql (format "WITH
vector_search AS (
  SELECT rowid, distance
  FROM data_embeddings
  WHERE vss_search(embedding, vector_from_json(json(?)))
  ORDER BY distance ASC
  LIMIT 40
)
SELECT rowid
FROM vector_search
WHERE rowid IN %s
ORDER BY distance ASC
LIMIT ?;"
			    id-list)
	       :params (list vec-json limit))))
	   (has-fts
	    (list
	     :sql (format "SELECT rowid
FROM data_fts
WHERE rowid IN %s AND data_fts MATCH ?
ORDER BY bm25(data_fts) ASC
LIMIT ?;"
			  id-list)
	     :params (list fts-q limit)))
	   (t nil)))))))

(defun elisa-find-similar (text collections on-done)
  "Find similar to TEXT results in COLLECTIONS.
Evaluate ON-DONE with result."
  (message "searching in collected data")
  (elisa--async-do
   (lambda () (elisa--find-similar text collections))
   on-done))

(defun elisa--split-by (func)
  "Split buffer content to list by FUNC."
  (let ((pt (point-min))
	(result nil))
    (save-excursion
      (goto-char (point-min))
      (while (not (eobp))
	(funcall func)
	(push (buffer-substring-no-properties pt (point)) result)
	(setq pt (point)))
      (nreverse (cl-remove-if #'string-empty-p result)))))

(defun elisa-split-by-sentence ()
  "Split byffer to list of sentences."
  (elisa--split-by #'forward-sentence))

(defun elisa-split-by-paragraph ()
  "Split buffer to list of paragraphs."
  (elisa--split-by #'forward-paragraph))

(defun elisa-dot-product (v1 v2)
  "Calculate the dot produce of vectors V1 and V2."
  (let ((result 0))
    (dotimes (i (length v1))
      (setq result (+ result (* (aref v1 i) (aref v2 i)))))
    result))

(defun elisa-magnitude (v)
  "Calculate magnitude of vector V."
  (let ((sum 0))
    (dotimes (i (length v))
      (setq sum (+ sum (* (aref v i) (aref v i)))))
    (sqrt sum)))

(defun elisa-cosine-similarity (v1 v2)
  "Calculate the cosine similarity of V1 and V2.
The return is a floating point number between 0 and 1, where the
closer it is to 1, the more similar it is."
  (let ((dot-product (elisa-dot-product v1 v2))
        (v1-magnitude (elisa-magnitude v1))
        (v2-magnitude (elisa-magnitude v2)))
    (if (and v1-magnitude v2-magnitude)
        (/ dot-product (* v1-magnitude v2-magnitude))
      0)))

(defun elisa-cosine-distance (v1 v2)
  "Calculate cosine-distance between V1 and V2."
  (- 1 (elisa-cosine-similarity v1 v2)))

(defun elisa--similarities (list)
  "Calculate cosine similarities between neighbour elements in LIST."
  (let ((head (car list))
	(tail (cdr list))
	(result nil))
    (while tail
      (push (elisa-cosine-similarity head (car tail)) result)
      (setq head (car tail))
      (setq tail (cdr tail)))
    (nreverse result)))

(defun elisa--distances (list)
  "Calculate cosine distances between neighbour elements in LIST."
  (let ((head (car list))
	(tail (cdr list))
	(result nil))
    (while tail
      (push (elisa-cosine-distance head (car tail)) result)
      (setq head (car tail))
      (setq tail (cdr tail)))
    (nreverse result)))

(defun elisa-split-semantically (&rest args)
  "Split buffer data semantically.
ARGS contains keys for fine control.

:function FUNC -- FUNC is a function for split buffer into chunks.

:threshold-amount K -- K is a breakpoint threshold amount.

than T, it will be packed into single semantic chunk."
  (if-let* ((func (or (plist-get args :function) elisa-semantic-split-function))
	    (k (or (plist-get args :threshold-amount) elisa-breakpoint-threshold-amount))
	    (chunks (elisa-filter-strings (funcall func)))
	    (embeddings (elisa-embeddings chunks))
	    (distances (elisa--distances embeddings))
	    (threshold (elisa-calculate-threshold k distances))
	    (current (car chunks))
	    (tail (cdr chunks)))
      (let* ((result nil))
        (dolist (el distances)
          (if (<= el threshold)
	      (setq current (concat current (car tail)))
	    (push current result)
	    (setq current (car tail)))
	  (setq tail (cdr tail)))
	(push current result)
	(cl-remove-if
	 #'string-empty-p
	 (mapcar (lambda (s)
		   (if s
		       (string-trim s)
		     ""))
		 (nreverse result))))
    (list (buffer-substring-no-properties (point-min) (point-max)))))

(defun elisa--read-ignore-file-regexps (directory)
  "Read ignore patterns from `elisa-ignore-patterns-files' in DIRECTORY."
  (mapcar #'wildcard-to-regexp
	  (flatten-tree
	   (mapcar (lambda (file)
		     (let ((filepath (expand-file-name file directory)))
		       (when (file-exists-p filepath)
			 (with-temp-buffer
			   (insert-file-contents filepath)
			   (split-string (buffer-string) "\n" t)))))
		   elisa-ignore-patterns-files))))

(defun elisa--text-file-p (filename)
  "Check if FILENAME contain text without opening an interactive buffer."
  (or (and (get-file-buffer filename) t)
      (with-temp-buffer
	(insert-file-contents-literally filename nil 0 8192)
	(not (search-forward "\0" nil t 1)))))

(defun elisa--file-list (directory)
  "List of files to parse in DIRECTORY."
  (let ((ignore-regexps (elisa--read-ignore-file-regexps directory)))
    (when elisa-ignore-invisible-files
      (push "$\\.[^/]*" ignore-regexps)
      (push "/\\.[^/]*" ignore-regexps))
    (seq-filter (lambda (file)
		  (and (not (seq-some (lambda (regexp)
					(string-match-p regexp file))
				      ignore-regexps))
		       (or
			(elisa-supported-complex-document-p file)
			(elisa--text-file-p file))))
		(directory-files-recursively directory ".*"))))

(defun elisa-parse-file (collection-id path &optional force)
  "Parse file PATH for COLLECTION-ID.
When FORCE parse even if already parsed."
  (let* ((db (elisa--db))
	 (canonical-path (elisa--canonical-path path))
	 (path-candidates (elisa--path-candidates path))
	 (placeholders (elisa--sql-placeholders (length path-candidates)))
	 (complex-p (elisa-supported-complex-document-p path))
	 (opened (unless complex-p (get-file-buffer canonical-path)))
	 (temp-buf nil)
	 (buf (cond
	       (complex-p
		(setq temp-buf (funcall elisa-complex-file-extraction-function path)))
	       (opened opened)
	       (t
		(setq temp-buf (generate-new-buffer " *elisa-parse-file*"))
		(with-current-buffer temp-buf
		  (insert-file-contents canonical-path))
		temp-buf))))
    (unwind-protect
	(when (buffer-live-p buf)
	  (let* ((file-hash (secure-hash 'sha256 buf))
		 (prev-hash (caar (sqlite-select
				   db
				   (format "SELECT hash FROM files WHERE collection_id = ? AND path IN %s LIMIT 1;"
					   placeholders)
				   (cons collection-id path-candidates)))))
	    (when (or force
		      (not prev-hash)
		      (not (string-equal file-hash prev-hash)))
	      (let* ((chunks (with-current-buffer buf
			       (elisa-filter-strings (elisa-split-semantically))))
		     (old-row-ids
		      (flatten-tree
		       (sqlite-select
			db
			(format "SELECT rowid FROM data WHERE collection_id = ? AND path IN %s;"
				placeholders)
			(cons collection-id path-candidates))))
		     (kind-id (elisa--kind-id db "file"))
		     (row-ids nil)
		     (new-items nil))
		(dolist (text chunks)
		  (let* ((chunk-hash (secure-hash 'sha256 text))
			 (existing (caar (sqlite-select
					  db
					  (format "SELECT rowid FROM data WHERE kind_id = ? AND collection_id = ? AND path IN %s AND hash = ? LIMIT 1;"
						  placeholders)
					  (append (list kind-id collection-id)
						  path-candidates
						  (list chunk-hash))))))
		    (if existing
			(push existing row-ids)
		      (push (cons chunk-hash text) new-items))))
		(setq new-items (nreverse new-items))
		(let* ((new-texts (mapcar #'cdr new-items))
		       (embeddings (when (and new-items
					      (elisa--table-exists-p db "data_embeddings"))
				     (elisa-embeddings new-texts))))
		  (elisa--with-transaction db
		    (cl-loop for item in new-items
			     for idx from 0
			     do (let ((rowid (elisa--insert-chunk
					      db kind-id collection-id canonical-path
					      (car item) (cdr item)
					      (when embeddings (nth idx embeddings)))))
				  (when rowid
				    (push rowid row-ids))))
		    (let ((delete-rows (cl-remove-if (lambda (id)
						       (memq id row-ids))
						     old-row-ids)))
		      (elisa--delete-data delete-rows))
		    (sqlite-execute
		     db
		     (format "DELETE FROM files WHERE collection_id = ? AND path IN %s;"
			     placeholders)
		     (cons collection-id path-candidates))
		    (sqlite-execute
		     db
		     "INSERT OR REPLACE INTO files (collection_id, path, hash) VALUES (?, ?, ?);"
		     (list collection-id canonical-path file-hash))))))))
      (when (and temp-buf (buffer-live-p temp-buf))
	(kill-buffer temp-buf)))))

(defun elisa--delete-from-table (table ids)
  "Delete IDS from TABLE."
  (when ids
    (let ((db (elisa--db)))
      (when (elisa--table-exists-p db table)
	(sqlite-execute
	 db
	 (format "DELETE FROM %s WHERE rowid IN %s;"
		 table
		 (elisa-sqlite-format-int-list ids)))))))

(defun elisa--delete-data (ids)
  "Delete data with IDS."
  (when ids
    (elisa--delete-from-table "data_fts" ids)
    (elisa--delete-from-table "data_embeddings" ids)
    (elisa--delete-from-table "data" ids)))

(defun elisa-parse-directory (dir)
  "Parse DIR as new collection synchronously."
  (setq dir (expand-file-name dir))
  (let* ((db (elisa--db))
	 (collection-id (elisa--ensure-collection db dir))
	 (files (elisa--file-list dir))
	 (all-paths (delete-dups
		     (apply #'append (mapcar #'elisa--path-candidates files)))))
    (elisa--with-transaction db
      (let ((delete-ids
	     (flatten-tree
	      (if all-paths
		  (sqlite-select
		   db
		   (format "SELECT rowid FROM data WHERE collection_id = ? AND path NOT IN %s;"
			   (elisa--sql-placeholders (length all-paths)))
		   (cons collection-id all-paths))
		(sqlite-select
		 db
		 "SELECT rowid FROM data WHERE collection_id = ?;"
		 (list collection-id))))))
	(elisa--delete-data delete-ids)
	(if all-paths
	    (sqlite-execute
	     db
	     (format "DELETE FROM files WHERE collection_id = ? AND path NOT IN %s;"
		     (elisa--sql-placeholders (length all-paths)))
	     (cons collection-id all-paths))
	  (sqlite-execute
	   db
	   "DELETE FROM files WHERE collection_id = ?;"
	   (list collection-id)))))
    (dolist (file files)
      (message "parsing %s" file)
      (elisa-parse-file collection-id file))))

;;;###autoload
(defun elisa-async-parse-directory (dir)
  "Parse DIR as new collection asyncronously."
  (interactive "DSelect directory: ")
  (elisa--async-do (lambda ()
		     (elisa-parse-directory
		      (expand-file-name dir)))))

(defvar eww-accept-content-types)
(defvar ellama-long-lines-length)

(defun elisa--shr-width ()
  "Return safe `shr-width' compatible with both old and new `ellama'."
  (- (if (and (boundp 'ellama-long-lines-length)
	      (numberp ellama-long-lines-length))
	 ellama-long-lines-length
       100)
     5))

(defun elisa-search-on (prompt site)
  "Search on SITE for PROMPT using duckduckgo."
  (elisa-search-duckduckgo (format "%s site:%s" prompt site)))

(defun elisa-search-arxiv (prompt)
  "Search for PROMPT on arxiv.org."
  (elisa-search-on prompt "arxiv.org"))

(defun elisa-search-duckduckgo (prompt)
  "Search duckduckgo for PROMPT and return list of urls."
  (require 'eww)
  (let* ((url (format "https://duckduckgo.com/html/?q=%s" (url-hexify-string prompt)))
	 (buffer-name
	  (condition-case err
	      (plz 'get url :as 'buffer
		:headers `(("Accept" . ,eww-accept-content-types)
			   ("Accept-Encoding" . "gzip")
			   ("User-Agent" . ,(url-http--user-agent-default-string))))
	    (error
	     (elisa--fail
	      "environment"
	      (format "DuckDuckGo request failed: %s" (error-message-string err))
	      "Check network access or switch `elisa-web-search-function' (e.g., `elisa-search-searxng').")))))
    (unwind-protect
	(with-current-buffer buffer-name
	  (goto-char (point-min))
	  (unless (search-forward "<!DOCTYPE" nil t)
	    (elisa--fail
	     "target"
	     "DuckDuckGo did not return an HTML results page (possible rate limit or challenge)."
	     "Retry later or switch `elisa-web-search-function' to `elisa-search-searxng'."))
	  (beginning-of-line)
	  (cl-remove-if
	   #'string-empty-p
	   (cl-remove-duplicates
	    (mapcar
	     (lambda (el)
	       (when el
		 (when-let* ((raw-href (dom-attr el 'href))
			     (parsed (cdar (url-parse-args raw-href))))
		   (string-trim-right (url-unhex-string parsed) "[&\\?].*"))))
	     (dom-by-tag
	      (libxml-parse-html-region
	       (point) (point-max))
	      'a))
	    :test #'string-equal)))
      (when (buffer-live-p buffer-name)
	(kill-buffer buffer-name)))))

(defun elisa-starts-with-lowercase-p (string)
  "Check if STRING start with lowercase character."
  (let ((category (get-char-code-property (seq-first string) 'general-category)))
    (or (eq 'Ll category)
	(eq 'Ps category))))

(defun elisa-dehyphen (text)
  "Dehyphen TEXT."
  (ignore-errors (with-temp-buffer
		   (insert (string-join
			    (mapcar #'string-trim (string-split text "\n"))
			    "\n"))
		   (goto-char (point-min))
		   (while (not (eobp))
		     (end-of-line)
		     (if (eq (preceding-char) ?-)
			 (progn
			   (delete-char 1)
			   (delete-char -1))
		       (forward-line)))
		   (buffer-substring-no-properties (point-min) (point-max)))))

(defun elisa-url-p (s)
  "Check if S is an url."
  (not (not (url-host (url-generic-parse-url s)))))

(defun elisa-parse-with-tika-buffer (file)
  "Parse FILE with tika."
  (let* ((new-file (if (elisa-url-p file)
		       (plz 'get file :as 'file)
		     file))
	 (url (format "%s/tika" (string-trim-right elisa-tika-url "/")))
	 (buf (plz 'put url :body (list 'file new-file) :as 'buffer))
	 (shr-use-fonts nil)
	 (shr-width (elisa--shr-width))
	 (data (with-current-buffer buf
		 (libxml-parse-html-region (point-min) (point-max))))
	 (prev-elt nil))
    (dolist (elt (dom-by-tag data 'p))
      (dolist (text (dom-children elt))
	;; trim string content
	(when-let* ((trimmed-text (string-trim text))
		    (new-elt (if (or (string-match "^[0-9]+$" trimmed-text)
				     (string= "" trimmed-text))
				 (progn (dom-remove-node data elt)
					nil)
			       (if (elisa-starts-with-lowercase-p trimmed-text)
				   (progn
				     (dom-remove-node data prev-elt)
				     (dom-node 'p nil (elisa-dehyphen
						       (concat
							(car (dom-children prev-elt))
							"\n" trimmed-text))))
				 (dom-node 'p nil (elisa-dehyphen trimmed-text))))))
	  (setq prev-elt new-elt)
	  (setq data (cl-nsubst new-elt elt data :test #'equal))))
      (when (eq (length (dom-children elt)) 0)
	(dom-remove-node data elt)))
    (with-current-buffer buf
      (delete-region (point-min) (point-max))
      (ignore-errors
	(shr-insert-document data))
      buf)))

(defun elisa-search-searxng (prompt)
  "Search searxng for PROMPT and return list of urls.
You can customize `elisa-searxng-url' to use non local instance."
  (let ((url (format "%s/search?format=json&q=%s" elisa-searxng-url (url-hexify-string prompt))))
    (thread-last
      (plz 'get url :as #'json-read)
      (alist-get 'results)
      (mapcar (lambda (el) (alist-get 'url el))))))

(defun elisa-get-webpage-buffer (url)
  "Get buffer with URL content, or nil when fetch fails."
  (require 'eww)
  (let ((buffer-name
	 (condition-case err
	     (plz 'get url :as 'buffer
	       :headers `(("Accept" . ,eww-accept-content-types)
			  ("Accept-Encoding" . "gzip")
			  ("User-Agent" . ,(url-http--user-agent-default-string))))
	   (error
	    (message "[elisa:target] Failed to fetch %s: %s"
		     url (error-message-string err))
	    nil)))
	;; fix one word lines for async execution
	(shr-use-fonts nil)
	(shr-width (elisa--shr-width)))
    (when buffer-name
      (with-current-buffer buffer-name
	(goto-char (point-min))
	(or (search-forward "<!DOCTYPE" nil t)
            (search-forward "<html" nil t))
	(beginning-of-line)
	(kill-region (point-min) (point))
	(condition-case err
	    (shr-insert-document (libxml-parse-html-region (point-min) (point-max)))
	  (error
	   (message "[elisa:target] Failed to render HTML for %s: %s"
		    url (error-message-string err))))
	(goto-char (point-min))
	(or (search-forward "<!DOCTYPE" nil t)
            (search-forward "<html" nil t))
	(beginning-of-line)
	(kill-region (point) (point-max))
	buffer-name))))

(defun elisa-get-webpage-buffer-pandoc (url)
  "Get buffer with URL content translated to markdown with pandoc."
  (let ((buffer-name (plz 'get url :as 'buffer)))
    (with-current-buffer buffer-name
      (shell-command-on-region
       (point-min) (point-max)
       (format "%s --from html --to plain" elisa-pandoc-executable)
       buffer-name t)
      buffer-name)))

(defun elisa-fts-query (prompt)
  "Return fts match query for PROMPT."
  (thread-last
    prompt
    (string-trim)
    (downcase)
    (string-replace "-" " ")
    (replace-regexp-in-string "[^[:alnum:] ]+" "")
    (string-trim)
    (replace-regexp-in-string "[[:space:]]+" " OR ")))

(defun elisa--rerank-request (prompt ids)
  "Generate rerank request body for PROMPT and IDS."
  (let ((docs
	 (mapcar
	  (lambda (row)
	    (let ((id (cl-first row))
		  (text (cl-second row)))
	      `(("id" . ,id) ("text" . ,text))))
	  (sqlite-select
	   (elisa--db)
	   (format
	    "SELECT rowid, data FROM data WHERE rowid IN %s;"
	    (elisa-sqlite-format-int-list ids))))))
    (json-encode `(("query" . ,prompt)
		   ("documents" . ,docs)))))

(defun elisa--do-rerank-request (prompt ids)
  "Call rerank service for PROMPT and IDS."
  (when ids
    (seq--into-list
     (alist-get 'data
		(plz 'post (format "%s/api/v1/rerank"
				   (string-remove-suffix "/" elisa-reranker-url))
		  :headers `(("Content-Type" . "application/json"))
		  :body-type 'text
		  :body (elisa--rerank-request prompt ids)
		  :as #'json-read)))))

(defun elisa-rerank (prompt ids)
  "Rerank IDS according to PROMPT and return top `elisa-limit' IDS."
  (let ((data (elisa--do-rerank-request prompt ids)))
    (mapcar (lambda (elt)
	      (alist-get 'id elt))
	    (take elisa-limit
		  (if elisa-reranker-similarity-threshold
		      (cl-remove-if (lambda (obj)
				      (< (alist-get 'similarity obj)
					 elisa-reranker-similarity-threshold))
				    data)
		    data)))))

(defun elisa-get-limit ()
  "Limit for elisa hybrid search."
  (if elisa-reranker-enabled
      elisa-reranker-limit
    elisa-limit))

(defun elisa--parse-web-page (collection-id url)
  "Parse URL into collection with COLLECTION-ID."
  (let* ((db (elisa--db))
	 (kind-id (elisa--kind-id db "web")))
    (message "collecting data from %S..." url)
    (if (elisa-supported-complex-document-p url)
	(elisa-parse-file collection-id url)
      (let ((new-items nil))
	(dolist (chunk (elisa-filter-strings (elisa-extact-webpage-chunks url)))
	  (let ((hash (secure-hash 'sha256 chunk)))
	    (unless (caar (sqlite-select
			   db
			   "SELECT rowid FROM data WHERE kind_id = ? AND collection_id = ? AND path = ? AND hash = ?;"
			   (list kind-id collection-id url hash)))
	      (push (cons hash chunk) new-items))))
	(setq new-items (nreverse new-items))
	(when new-items
	  (let* ((texts (mapcar #'cdr new-items))
		 (embeddings
		  (when (elisa--table-exists-p db "data_embeddings")
		    (condition-case err
			(elisa-embeddings texts)
		      (error
		       (elisa--fail
			"environment"
			(format "Embedding calculation failed for %s: %s"
				url (error-message-string err))
			"Verify `elisa-embeddings-provider' is reachable and retry."))))))
	    (elisa--with-transaction db
	      (cl-loop for item in new-items
		       for idx from 0
		       do (elisa--insert-chunk
			   db kind-id collection-id url
			   (car item) (cdr item)
			   (when embeddings (nth idx embeddings)))))))))))

(defun elisa--web-search (prompt &optional collection)
  "Search the web for PROMPT.  Parse result to COLLECTION if provided."
  (let* ((db (elisa--db))
	 (col (or collection prompt))
	 (collection-id (elisa--ensure-collection db col))
	 (urls (funcall elisa-web-search-function prompt))
	 (collected-pages 0))
    (dolist (url urls)
      (when (< collected-pages elisa-web-pages-limit)
	(elisa--parse-web-page collection-id url)
	(cl-incf collected-pages)))))

(defun elisa--session-for-id (session-id)
  "Return live Ellama session for SESSION-ID, or nil."
  (when-let* ((id (or session-id ellama--current-session-id))
	      (buf (ellama-get-session-buffer id)))
    (when (buffer-live-p buf)
      (with-current-buffer buf
	ellama--current-session))))

(defun elisa--set-session-research-data (session-id research-data)
  "Persist RESEARCH-DATA under `:elisa' in SESSION-ID.
Preserves all non-`:elisa' keys already stored in session extra data."
  (when-let* ((id (or session-id ellama--current-session-id))
	      (buf (ellama-get-session-buffer id)))
    (when (buffer-live-p buf)
      (with-current-buffer buf
	(when ellama--current-session
	  (let ((extra (copy-sequence (ellama-session-extra ellama--current-session))))
	    (setf (ellama-session-extra ellama--current-session)
		  (plist-put extra :elisa research-data)))
	  (ellama--save-session))))))

(defun elisa--rewrite-prompt (prompt action &optional session-id)
  "Rewrite PROMPT if `elisa-prompt-rewriting-enabled'.
Call ACTION with new prompt.  Optional SESSION-ID scopes the rewrite session."
  (let* ((sid (or session-id ellama--current-session-id))
	 (session (elisa--session-for-id sid)))
    (if (and elisa-prompt-rewriting-enabled
	     session
	     (string= (llm-name (ellama-session-provider session))
		      (llm-name elisa-chat-provider)))
	(with-current-buffer (get-buffer-create (make-temp-name "elisa"))
	  (ellama-stream
	   (format elisa-rewrite-prompt-template prompt)
	   :session session
	   :buffer (current-buffer)
	   :provider elisa-chat-provider
	   :on-done action))
      (funcall action prompt))))

;;;###autoload
(defun elisa-web-search (prompt &optional session-id)
  "Search the web for PROMPT.
Optional SESSION-ID scopes async callbacks to the originating session."
  (interactive "sAsk elisa with web search: ")
  (let ((sid (or session-id ellama--current-session-id)))
    (elisa--rewrite-prompt
     prompt
     (lambda (rewritten)
       (elisa--web-search-internal rewritten sid))
     sid)))

(defun elisa--web-search-internal (prompt &optional session-id)
  "Search the web for PROMPT scoped to optional SESSION-ID."
  (message "searching the web")
  (let* ((sid (or session-id ellama--current-session-id))
	 (session (elisa--session-for-id sid))
	 (research-data (when session (plist-get (ellama-session-extra session) :elisa)))
	 (theme (when research-data (plist-get research-data :theme))))
    (elisa--async-do
     (lambda () (elisa--web-search prompt theme))
     (lambda (_)
       (elisa-find-similar
	prompt (list (or theme prompt))
	(lambda (query) (elisa-retrieve-ask query prompt sid)))))))

(defun elisa--research-fill-context (lst on-done)
  "Search the web for every prompt in LST and fill relevant data to context.
Call ON-DONE function after that."
  (message "searching the web for context")
  (if (not lst)
      (funcall on-done)
    (let ((prompt (car lst))
	  (remaining (cdr lst)))
      (elisa--async-do
       (lambda () (elisa--web-search prompt))
       (lambda (_)
	 (elisa-find-similar
	  prompt (list prompt)
	  (lambda (query) (elisa-retrieve-and-call-callback
			   query
			   prompt
			   (lambda ()
			     (elisa--research-fill-context remaining on-done))))))))))

(defun elisa-retrieve-and-call-callback (query prompt callback)
  "Retrieve data with QUERY, PROMPT and call CALLBACK with the result."
  (elisa--async-do
   (lambda () (elisa--retrieve-ids query prompt))
   (lambda (result)
     (if result
         (mapc (lambda (row) (elisa--add-data-to-context row)) result)
       (ellama-context-add-text "No related documents found."))
     (funcall callback))))

(defun elisa--extract-topic-content (topic &optional session-id)
  "Extract TOPIC content from research session SESSION-ID."
  (let* ((sid (or session-id ellama--current-session-id))
	 (buf (ellama-get-session-buffer sid))
	 (content (with-current-buffer buf
		    (save-mark-and-excursion
		      (save-match-data
			(goto-char (point-min))
			(search-forward (format "<TOPIC>
%s
</TOPIC>" topic))
			(search-backward (concat
					  (ellama-get-nick-prefix-for-mode)
					  " "
					  ellama-user-nick
					  ":"))
			(buffer-substring-no-properties (point) (point-max)))))))
    (if (with-current-buffer buf
	  (derived-mode-p 'org-mode))
	(ellama-convert-org-to-md content)
      content)))

(defconst elisa--extract-link-regexp "^\\[.+\\](\\(.+\\)) \\[.+\\](.+)$"
  "Extract link regexp.")

(defun elisa--extract-links (text)
  "Extract links from TEXT."
  (with-temp-buffer
    (save-match-data
      (insert text)
      (goto-char (point-min))
      (let ((res))
	(while (search-forward-regexp elisa--extract-link-regexp nil t)
	  (cl-pushnew (match-string-no-properties 1) res :test #'string=))
	(reverse res)))))

(defun elisa--create-sources-list (links)
  "Create sources list from LINKS."
  (format "Sources:
%s" (string-join
     (let ((i 1))
       (mapcar (lambda (link)
		 (prog1
		     (format "%s. %s" i link)
		   (cl-incf i)))
	       links))
     "\n")))

(defun elisa--sanitize-path-component (name)
  "Sanitize NAME into a safe single path component."
  (let* ((raw (if (stringp name) name ""))
	 (cleaned (replace-regexp-in-string
		   "[/\\\\\0\n\r\t]+" "-"
		   (replace-regexp-in-string "\\.\\." "-" raw)))
	 (collapsed (replace-regexp-in-string "-+" "-" cleaned))
	 (trimmed (string-trim collapsed "[ .-]+" "[ .-]+")))
    (if (string-empty-p trimmed) "untitled" trimmed)))

(defun elisa--research-report-path (theme topic)
  "Build a containment-checked report file path for THEME and TOPIC."
  (let* ((root (file-name-as-directory
		(expand-file-name (file-name-concat elisa-db-directory "research"))))
	 (safe-theme (elisa--sanitize-path-component theme))
	 (safe-topic (elisa--sanitize-path-component topic))
	 (dir (file-name-as-directory (expand-file-name safe-theme root)))
	 (file (expand-file-name (concat safe-topic ".org") dir)))
    (unless (and (string-prefix-p root dir)
		 (string-prefix-p root file)
		 (not (string-equal dir root)))
      (elisa--fail
       "policy"
       (format "Refusing to write research report outside %s." root)
       "Provide a plain theme and topic name without path traversal segments."))
    file))

(defun elisa--write-research-report (theme topic content)
  "Write rendered report CONTENT for THEME and TOPIC headlessly.
Return the written file path."
  (let* ((root (expand-file-name (file-name-concat elisa-db-directory "research")))
	 (file (elisa--research-report-path theme topic))
	 (dir (file-name-directory file)))
    (make-directory dir t)
    (unless (file-in-directory-p (file-truename dir) (file-truename root))
      (elisa--fail
       "policy"
       (format "Resolved research report directory %s escapes %s." dir root)
       "Remove symlinks from the research output directory and retry."))
    (with-temp-file file
      (insert content))
    file))

(defun elisa--generate-topic-report (theme topic content sources)
  "Generate TOPIC report based on provided CONTENT and SOURCES.
TOPIC is a part of THEME."
  (ellama-instant
   (format "<INSTRUCTIONS>
Create a detailed report on the specified research topic using the
provided research log as your primary reference and the sources list.
Include links to all cited sources, formatted as [N], where N
corresponds to the source number.
</INSTRUCTIONS>
<TOPIC>
%s
</TOPIC>
<SOURCES>
%s
</SOURCES>
<LOG>
%s
</LOG>" topic sources content)
   :provider elisa-chat-provider
   :on-done (lambda (report)
	      (let ((file (elisa--write-research-report
			   theme topic
			   (ellama--translate-markdown-to-org-filter report))))
		(message "Saved research report to %s" file)))))

;;;###autoload
(defun elisa-research-continue (&optional session-id)
  "Continue current research in optional SESSION-ID."
  (interactive)
  (let* ((sid (or session-id ellama--current-session-id))
	 (session (elisa--session-for-id sid))
	 (research-data (when session (plist-get (ellama-session-extra session) :elisa)))
	 (topics (plist-get research-data :topics))
	 (topic (car topics))
	 (question (car (plist-get topic :questions))))
    (when question
      (elisa-web-search question sid))))

(defun elisa--research-advance-state (research-data open-questions filter-fn similar-fn)
  "Advance RESEARCH-DATA deterministically after answering the current question.
OPEN-QUESTIONS is the list of newly extracted follow-up questions.
FILTER-FN is called as (funcall FILTER-FN THEME TOPIC NEW-QUESTIONS) when new
non-duplicate questions exist.  SIMILAR-FN compares two questions for semantic
duplication.
Return a plist `(:state NEW-DATA :action ACTION :completed-topic TOPIC-STR)',
where ACTION is one of `continue', `next-topic', `done', or `budget-exceeded'."
  (let* ((theme (plist-get research-data :theme))
	 (topics (plist-get research-data :topics))
	 (topic (car topics))
	 (other-topics (cdr topics))
	 (topic-str (when topic (plist-get topic :topic)))
	 (old-questions (when topic (plist-get topic :questions)))
	 (current-question (car old-questions))
	 (remaining-questions (cdr old-questions))
	 (prev-processed (plist-get research-data :processed-questions))
	 (processed-questions (if current-question
				  (cons current-question prev-processed)
				prev-processed))
	 (step-count (1+ (or (plist-get research-data :step-count) 0)))
	 (topic-steps (1+ (or (plist-get topic :answered-count) 0)))
	 (topic-budget-hit (and (> elisa-research-max-questions-per-topic 0)
				(>= topic-steps elisa-research-max-questions-per-topic)))
	 (new-open
	  (when (and topic-str (not topic-budget-hit))
	    (let ((seen (append processed-questions remaining-questions))
		  (acc nil))
	      (dolist (q open-questions)
		(when (and (stringp q)
			   (not (elisa-string-empty-p q))
			   (not (cl-member q seen :test similar-fn)))
		  (push q seen)
		  (push q acc)))
	      (nreverse acc))))
	 (accepted-new (when (and new-open filter-fn)
			 (funcall filter-fn theme topic-str new-open)))
	 (next-questions (unless topic-budget-hit
			   (append remaining-questions accepted-new)))
	 (new-topics (if next-questions
			 (cons (list :topic topic-str
				     :questions next-questions
				     :answered-count topic-steps)
			       other-topics)
		       other-topics))
	 (new-state (list :theme theme
			  :topics new-topics
			  :processed-questions processed-questions
			  :step-count step-count))
	 (global-budget-hit (and (> elisa-research-max-steps 0)
				 (>= step-count elisa-research-max-steps)))
	 (action (cond
		  ((or (not theme) (not new-topics)) 'done)
		  (global-budget-hit 'budget-exceeded)
		  ((not next-questions) 'next-topic)
		  (t 'continue))))
    (list :state new-state
	  :action action
	  :completed-topic (when (or (not next-questions) (eq action 'done))
			     topic-str))))

(defun elisa--filter-questions (theme topic questions)
  "Filter QUESTIONS by importance and relevance to THEME and TOPIC."
  (mapcar
   (lambda (el) (plist-get el :question))
   (cl-remove-if
    (lambda (el)
      (< (* 5 (+ (plist-get el :relevance)
		 (plist-get el :importance)))
	 elisa-research-focus-percent))
    (plist-get
     (json-parse-string
      (llm-chat elisa-chat-provider
		(llm-make-chat-prompt
		 (format elisa-research-question-filter-template
			 theme
			 topic
			 (string-join questions
				      "\n"))
		 :response-format
		 '(:type object :properties
			 (:checks
			  (:description
			   "Checks for every question"
			   :type array
			   :items (:type
				   object
				   :properties
				   (:question
				    (:type string)
				    :relevance (:description
						"Relevance to the topic (0-10)"
						:type integer)
				    :importance (:description
						 "Significance to the topic (0-10)"
						 :type integer))
				   :required ["question" "relevance" "importance"])))
			 :required ["checks"])))
      :object-type 'plist)
     :checks))))

(defun elisa-research-finish-step (response &optional session-id)
  "Finish research step.  Handle RESPONSE for optional SESSION-ID."
  (let ((sid (or session-id ellama--current-session-id)))
    (ellama-extract-string-list-async
     "open questions"
     (lambda (open-questions)
       (let* ((session (elisa--session-for-id sid))
	      (research-data (when session (plist-get (ellama-session-extra session) :elisa)))
	      (theme (plist-get research-data :theme))
	      (topic-str (plist-get (car (plist-get research-data :topics)) :topic))
	      (testfn (if topic-str
			  (ellama-make-semantic-similar-p-with-context
			   (format "Research.\nTheme: %s\nTopic: %s" theme topic-str))
			#'string-equal))
	      (transition (elisa--research-advance-state
			   research-data open-questions #'elisa--filter-questions testfn))
	      (new-state (plist-get transition :state))
	      (action (plist-get transition :action))
	      (completed-topic (plist-get transition :completed-topic)))
	 (when session
	   (elisa--set-session-research-data sid new-state))
	 (ellama-context-reset)
	 (when (and theme completed-topic)
	   (let* ((content (elisa--extract-topic-content completed-topic sid))
		  (links (elisa--extract-links content))
		  (sources (elisa--create-sources-list links)))
	     (elisa--generate-topic-report theme completed-topic content sources)))
	 (pcase action
	   ('done
	    (when theme
	      (message "research for \"%s\" done" theme)))
	   ('budget-exceeded
	    (message "research for \"%s\" reached step limit (%d)"
		     theme elisa-research-max-steps))
	   ('next-topic
	    (elisa-generate-questions sid))
	   ('continue
	    (elisa-research-continue sid)))))
     response)))

(defun elisa-retrieve-ask (query prompt &optional session-id)
  "Retrieve data with QUERY and ask elisa for PROMPT in optional SESSION-ID."
  (let ((sid (or session-id ellama--current-session-id)))
    (elisa-retrieve-and-call-callback
     query
     prompt
     (lambda ()
       (if-let* ((session (elisa--session-for-id sid))
		 (research-data (plist-get (ellama-session-extra session) :elisa))
		 (theme (plist-get research-data :theme))
		 (topics (plist-get research-data :topics))
		 (topic (car topics))
		 (topic-str (plist-get topic :topic)))
	   (ellama-chat
	    (format elisa-research-question-prompt-template theme topic-str prompt)
	    nil :provider elisa-chat-provider
	    :on-done (lambda (response)
		       (elisa-research-finish-step response sid)))
	 (ellama-chat
	  (format elisa-chat-prompt-template prompt)
	  nil :provider elisa-chat-provider))))))

(defun elisa--add-data-to-context (row)
  "Add data from ROW to the context."
  (when-let* ((kind (cl-first row))
	      (path (cl-second row))
	      (text (cl-third row)))
    (pcase kind
      ("web"
       (ellama-context-add-webpage-quote-noninteractive path path text))
      ("file"
       (ellama-context-add-file-quote-noninteractive path text))
      ("info"
       (ellama-context-add-info-node-quote-noninteractive path text)))))

(defun elisa--retrieve-ids (query prompt)
  "Retrieve IDs based on QUERY and PROMPT."
  (when query
    (let* ((db (elisa--db))
	   (raw-ids (flatten-tree
		     (cond
		      ((stringp query)
		       (sqlite-select db query))
		      ((and (listp query) (plist-get query :sql))
		       (sqlite-select db (plist-get query :sql)
				      (plist-get query :params)))
		      (t nil))))
	   (ids (if elisa-reranker-enabled
		    (elisa-rerank prompt raw-ids)
		  (take elisa-limit raw-ids))))
      (when ids
	(sqlite-select
	 db
	 (format
	  "SELECT k.name, d.path, d.data
	FROM data AS d
	LEFT JOIN kinds k ON k.rowid = d.kind_id
	WHERE d.rowid in %s;"
	  (elisa-sqlite-format-int-list ids)))))))

(defun elisa--info-valid-p (name)
  "Return NAME if info is valid."
  (with-temp-buffer
    (ignore-errors
      (info name (current-buffer))
      name)))

(defun elisa-get-builtin-manuals ()
  "Get builtin manual names list."
  (mapcar
   #'file-name-base
   (cl-remove-if-not
    (lambda (s)
      (or (string-suffix-p ".info" s)
	  (string-suffix-p ".info.gz" s)))
    (directory-files (with-temp-buffer
		       (info "emacs" (current-buffer))
		       (file-name-directory Info-current-file))))))

(defun elisa-get-external-manuals ()
  "Get external manual names list."
  (thread-last
    (process-lines
     elisa-find-executable
     (file-truename (file-name-concat user-emacs-directory "elpa"))
     "-name" "*.info")
    (mapcar #'file-name-base)
    (seq-uniq)
    (mapcar #'elisa--info-valid-p)
    (cl-remove-if #'not)))

(defun elisa-parse-builtin-manuals ()
  "Parse builtin manuals."
  (mapc (lambda (s)
	  (elisa-parse-info-manual s "builtin manuals"))
	(elisa-get-builtin-manuals)))

(defun elisa-parse-external-manuals ()
  "Parse external manuals."
  (mapc (lambda (s)
	  (elisa-parse-info-manual s "external manuals"))
	(elisa-get-external-manuals)))

(defun elisa-parse-all-manuals ()
  "Parse all manuals."
  (elisa-parse-builtin-manuals)
  (elisa-parse-external-manuals))

(defun elisa--reopen-db ()
  "Reopen database."
  (when elisa-db
    (ignore-errors (sqlite-close elisa-db))
    (setq elisa-db nil))
  (elisa--db))

(defconst elisa--async-include-regexp
  "\\`\\(?:elisa-\\|ellama-long-lines-length\\'\\|load-path\\'\\|Info-directory-list\\'\\)"
  "Regexp of variables injected into `elisa--async-do' worker processes.")

(defconst elisa--async-exclude-regexp
  "\\`elisa-db\\'"
  "Regexp of variables excluded from `elisa--async-do' worker processes.")

(defun elisa--async-do (func &optional on-done)
  "Do FUNC asynchronously.
Call ON-DONE callback with result as an argument after FUNC evaluation done."
  (if elisa-force-sync
      (if on-done
	  (funcall on-done (funcall func))
	(funcall func))
    (let* ((command real-this-command)
	   (reporter (make-progress-reporter (if command
						 (prin1-to-string command)
					       "elisa async processing")))
	   (timer (run-at-time t 0.2 (lambda () (progress-reporter-update reporter)))))
      (async-start `(lambda ()
		      (condition-case err
			  (progn
			    ,(async-inject-variables
			      elisa--async-include-regexp
			      nil
			      elisa--async-exclude-regexp)
			    (require 'elisa)
			    (list :ok (,func)))
			(error
			 (list :error (error-message-string err)))))
		   (lambda (res)
		     (unwind-protect
			 (progn
			   (when (timerp timer)
			     (cancel-timer timer))
			   (progress-reporter-done reporter)
			   (when elisa-db
			     (elisa--reopen-db)))
		       (pcase res
			 (`(:error ,msg)
			  (message "[elisa:environment] Async task failed: %s" msg))
			 (`(:ok ,val)
			  (when on-done
			    (funcall on-done val)))
			 (_
			  (when on-done
			    (funcall on-done res))))))))))

(defun elisa-extact-webpage-chunks (url)
  "Extract semantic chunks for webpage fetched from URL."
  (when-let* ((buf (funcall elisa-webpage-extraction-function url)))
    (unwind-protect
	(with-current-buffer buf
	  (elisa-split-semantically))
      (when (buffer-live-p buf)
	(kill-buffer buf)))))

;;;###autoload
(defun elisa-async-parse-builtin-manuals ()
  "Parse builtin manuals asyncronously."
  (interactive)
  (message "Begin parsing builtin manuals.")
  (elisa--async-do 'elisa-parse-builtin-manuals))

;;;###autoload
(defun elisa-async-parse-external-manuals ()
  "Parse external manuals asyncronously."
  (interactive)
  (message "Begin parsing external manuals.")
  (elisa--async-do 'elisa-parse-external-manuals))

;;;###autoload
(defun elisa-async-parse-all-manuals ()
  "Parse all manuals asyncronously."
  (interactive)
  (message "Begin parsing manuals.")
  (elisa--async-do 'elisa-parse-all-manuals))

;;;###autoload
(defun elisa-reparse-current-collection ()
  "Incrementally reparse current directory collection.
It does nothing if buffer file not inside one of existing collections."
  (interactive)
  (when-let* ((collections (flatten-tree
			    (sqlite-select
			     (elisa--db)
			     "SELECT name FROM collections;")))
	      (dirs (cl-remove-if-not #'file-directory-p collections))
	      (file (buffer-file-name))
	      (collection (cl-find-if (lambda (dir)
					(file-in-directory-p file dir))
				      dirs)))
    (elisa-async-parse-directory collection)))

;;;###autoload
(defun elisa-disable-collection (&optional collection)
  "Disable COLLECTION."
  (interactive)
  (let ((col (or collection
		 (completing-read
		  "Disable collection: "
		  elisa-enabled-collections))))
    (setq elisa-enabled-collections
	  (cl-remove col elisa-enabled-collections :test #'string=))))

;;;###autoload
(defun elisa-disable-all-collections ()
  "Disable all collections."
  (interactive)
  (mapc #'elisa-disable-collection elisa-enabled-collections))

;;;###autoload
(defun elisa-enable-collection (&optional collection)
  "Enable COLLECTION."
  (interactive)
  (let ((col (or collection
		 (completing-read
		  "Enable collection: "
		  (cl-remove-if
		   (lambda (c)
		     (cl-find c elisa-enabled-collections :test #'string=))
		   (flatten-tree
		    (sqlite-select
		     (elisa--db)
		     "SELECT name FROM collections;")))))))
    (cl-pushnew col elisa-enabled-collections :test #'string=)))

;;;###autoload
(defun elisa-enable-all-collections ()
  "Enable all collections."
  (interactive)
  (let ((all-collections
	 (flatten-tree
	  (sqlite-select
	   (elisa--db)
	   "SELECT DISTINCT name FROM collections;"))))
    (dolist (col all-collections)
      (cl-pushnew col elisa-enabled-collections :test #'string=))))

;;;###autoload
(defun elisa-create-empty-collection (&optional collection)
  "Create new empty COLLECTION."
  (interactive "sNew collection name: ")
  (elisa--ensure-collection (elisa--db) collection))

;;;###autoload
(defun elisa-add-file-to-collection (file collection)
  "Add FILE to COLLECTION."
  (interactive
   (list
    (read-file-name "File: ")
    (completing-read
     "Enable collection: "
     (flatten-tree
      (sqlite-select
       (elisa--db)
       "SELECT name FROM collections;")))))
  (let ((collection-id (elisa--require-collection-id (elisa--db) collection)))
    (elisa--async-do (lambda () (elisa-parse-file collection-id file)))))

;;;###autoload
(defun elisa-add-webpage-to-collection (url collection)
  "Add webpage by URL to COLLECTION."
  (interactive
   (list
    (if-let* ((url (or (thing-at-point 'url)
		       (shr-url-at-point nil))))
	url
      (read-string "Enter URL you want to summarize: "))
    (completing-read
     "Enable collection: "
     (flatten-tree
      (sqlite-select
       (elisa--db)
       "SELECT name FROM collections;")))))
  (let ((collection-id (elisa--require-collection-id (elisa--db) collection)))
    (elisa--async-do (lambda () (elisa--parse-web-page collection-id url)))))

;;;###autoload
(defun elisa-remove-collection (&optional collection)
  "Remove COLLECTION."
  (interactive)
  (let* ((db (elisa--db))
	 (col (or collection
		  (completing-read
		   "Remove collection: "
		   (flatten-tree
		    (sqlite-select
		     db
		     "SELECT name FROM collections;")))))
	 (collection-id (elisa--require-collection-id db col))
	 (delete-ids (flatten-tree
		      (sqlite-select
		       db
		       "SELECT rowid FROM data WHERE collection_id = ?;"
		       (list collection-id)))))
    (elisa-disable-collection col)
    (elisa--with-transaction db
      (sqlite-execute
       db
       "DELETE FROM files WHERE collection_id = ?;"
       (list collection-id))
      (elisa--delete-data delete-ids)
      (sqlite-execute
       db
       "DELETE FROM collections WHERE rowid = ?;"
       (list collection-id)))))

(defun elisa--gen-chat (&optional collections)
  "Generate function for chat with elisa based on COLLECTIONS."
  (let ((cols (or collections elisa-enabled-collections)))
    (lambda (prompt)
      (elisa-find-similar
       prompt cols
       (lambda (query) (elisa-retrieve-ask query prompt))))))

;;;###autoload
(defun elisa-chat (prompt &optional collections)
  "Send PROMPT to elisa.
Find similar quotes in COLLECTIONS and add it to context."
  (interactive "sAsk elisa: ")
  (let ((cols (or collections elisa-enabled-collections)))
    (elisa--rewrite-prompt prompt (elisa--gen-chat cols))))

(defun elisa-recalculate-embeddings ()
  "Recalculate and save new embeddings after embedding provider change."
  (let* ((db (elisa--db))
	 (empty-ids (flatten-tree
		     (sqlite-select db "SELECT rowid FROM data WHERE data = '';"))))
    (when empty-ids
      (elisa--with-transaction db
	(elisa--delete-data empty-ids)))
    (let* ((data-rows (sqlite-select db "SELECT rowid, data FROM data;"))
	   (texts (mapcar #'cadr data-rows))
	   (rowids (mapcar #'car data-rows))
	   (embeddings (when texts (elisa-embeddings texts)))
	   (len (length rowids))
	   (i 0))
      (when (elisa--vss-extensions-available-p)
	(sqlite-execute db (elisa-data-embeddings-drop-table-sql))
	(sqlite-execute db (elisa-data-embeddings-create-table-sql))
	(elisa--with-transaction db
	  (while (< i len)
	    (let ((rowid (nth i rowids))
		  (embedding (nth i embeddings)))
	      (sqlite-execute
	       db
	       "INSERT INTO data_embeddings(rowid, embedding) VALUES (?, vector_from_json(json(?)));"
	       (list rowid (json-encode embedding)))
	      (setq i (1+ i)))))))))

;;;###autoload
(defun elisa-async-recalculate-embeddings ()
  "Recalculate embeddings asynchronously."
  (interactive)
  (elisa--async-do 'elisa-recalculate-embeddings))

(defvar elisa--research-theme nil)

(defun elisa-research-extract-topics-async (text &optional theme session-id)
  "Extract topics from TEXT asynchronously for THEME and SESSION-ID.
Set extracted topics to ellama session data."
  (interactive)
  (let ((active-theme (or theme elisa--research-theme))
	(sid (or session-id ellama--current-session-id)))
    (ellama-extract-string-list-async
     "topics"
     (lambda (res)
       (let ((research-data
	      (list :theme active-theme
		    :topics (mapcar (lambda (topic)
				      (list :topic topic :questions nil :answered-count 0))
				    res)
		    :processed-questions nil
		    :step-count 0)))
	 (elisa--set-session-research-data sid research-data)
	 (elisa-generate-questions sid)))
     text)))

(defun elisa-generate-questions (&optional session-id)
  "Generate questions for current topic in research session SESSION-ID."
  (when-let* ((sid (or session-id ellama--current-session-id))
	      (session (elisa--session-for-id sid))
	      (research-data (plist-get (ellama-session-extra session) :elisa))
	      (theme (plist-get research-data :theme))
	      (topics (plist-get research-data :topics))
	      (topic (car topics))
	      (other-topics (cdr topics))
	      (topic-str (plist-get topic :topic)))
    (ellama-chat (format elisa-research-questions-generator-template theme topic-str)
		 nil
		 :provider elisa-chat-provider
		 :on-done (lambda (res)
			    (ellama-extract-string-list-async
			     "questions"
			     (lambda (questions)
			       (let* ((live-session (elisa--session-for-id sid))
				      (live-data (when live-session
						   (plist-get (ellama-session-extra live-session) :elisa)))
				      (processed (plist-get (or live-data research-data) :processed-questions))
				      (step-count (or (plist-get (or live-data research-data) :step-count) 0))
				      (clean-questions (elisa-filter-strings questions))
				      (new-topics (if clean-questions
						      (cons (list :topic topic-str
								  :questions clean-questions
								  :answered-count 0)
							    other-topics)
						    other-topics))
				      (new-data (list :theme theme
						      :topics new-topics
						      :processed-questions processed
						      :step-count step-count)))
				 (elisa--set-session-research-data sid new-data)
				 (cond
				  (clean-questions
				   (elisa-web-search (car clean-questions) sid))
				  (other-topics
				   (elisa-generate-questions sid))
				  (t
				   (message "research for \"%s\" done" theme)))))
			     res)))))

;;;###autoload
(defun elisa-research (theme)
  "Research for THEME."
  (interactive "sResearch topic: ")
  (setq elisa--research-theme theme)
  (ellama-instant (format elisa-research-context-queries-generator-template theme)
		  :provider elisa-chat-provider
		  :on-done (lambda (res)
			     (ellama-extract-string-list-async
			      "queries"
			      (lambda (lst)
				(elisa--research-fill-context
				 lst
				 (lambda ()
				   (elisa-research-generate-topics theme))))
			      res))))

;;;###autoload
(defun elisa-research-generate-topics (theme)
  "Generate topics for research THEME."
  (interactive "sResearch topic: ")
  (ellama-chat (format
		elisa-research-topics-generator-template
		theme)
	       t
	       :provider elisa-chat-provider
	       :on-done (lambda (text)
			  (elisa-research-extract-topics-async
			   text theme ellama--current-session-id))))

(provide 'elisa)
;;; elisa.el ends here.
