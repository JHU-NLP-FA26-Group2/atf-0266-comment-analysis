# atf-comments

Team (Group 2): David Carrillo, Dontavious Jennings and Rebekah Spicuglia.

Code for the EN.705.641 final project (Group 2): stance, arguments and self-disclosed roles in the public comments on ATF-2026-0266, the proposed rule "Revising Non-Over-the-Counter Firearms Transaction Requirements" (RIN 1140-AB05).

## Results

Three of us hand-coded 300 distinct comment texts with the codebook. 90 were read twice, the third coder settled the 57 places where two reads differed, and 60 texts were held out as the test set. Agreement on the test texts before adjudication was alpha 0.96 for stance, 1.00 for the role group and 0.63 to 1.00 across the 12 arguments.

Test scores are macro F1 on the 60 test texts, with 95% bootstrap intervals over template families.

| Model | Stance | Arguments | Role group |
| --- | --- | --- | --- |
| Majority baseline | 0.22 (0.20 to 0.30) | 0.07 (0.06 to 0.08) | 0.23 (0.19 to 0.27) |
| TF-IDF + logistic regression | 0.36 (0.22 to 0.49) | 0.50 (0.42 to 0.56) | 0.73 (0.60 to 0.84) |
| Frozen BERT + PyTorch classifier | 0.54 (0.38 to 0.66) | 0.60 (0.50 to 0.67) | 0.71 (0.58 to 0.82) |
| gpt-6.2-astra, zero-shot | 0.95 (0.74 to 1.00) | 0.88 (0.79 to 0.92) | 0.94 (0.85 to 1.00) |

The LLM matched the final stance on 59 of the 60 test texts. TF-IDF and BERT got 80% of stances right, where always answering oppose gets 77%. The LLM run used the locked prompt with no examples (the proposal planned few-shot), with contact details redacted first, on 2026-12-10. It was run on dev and then once on test.

Scaled up from the human labels to the whole docket, the stance shares depend on what is counted.

| Counted | Oppose | Revisions needed | Support | No stance |
| --- | --- | --- | --- | --- |
| Every submission | 75.6% (73.1 to 78.3) | 15.8% (15.0 to 16.8) | 6.2% (4.2 to 8.5) | 2.3% (1.1 to 3.8) |
| Every distinct text | 67.3% | 22.4% | 7.2% | 3.1% |
| Every template family once | 80.4% | 3.6% | 11.2% | 4.7% |

Almost all of the revisions needed share is one campaign of 459 differently worded privacy letters. The 183 submissions under 15 words were never sampled, and with them oppose is between 71.8% and 76.9% of all 3,582.

`results/` has the numbers behind this section: agreement, each model's settings and scores on dev and test, the prevalence estimates for every field, and the LLM run records. It also keeps the LLM's saved answers and its two prediction files, which hold the short quotes it gave as evidence from the redacted comments. Everything else there is totals.

## Architecture

![How the pieces of the package connect](docs/architecture.png)

`docs/architecture.drawio` is the editable source: open it at draw.io.

## Setup

Everything under `data/` is stored with Git LFS, not in git itself. Install git-lfs (git-lfs.com) before you clone or pull, then clone:

```bash
git lfs install
git clone https://github.com/JHU-NLP-FA26-Group2/atf-0266-comment-analysis.git
```

In a clone you already have, run `git lfs install` and then `git pull`. If a file under `data/` opens as a few lines starting with `version https://git-lfs.github.com/spec/v1`, it is only a pointer: run `git lfs pull` to download the real file.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

With uv: `uv venv .venv && uv pip install --python .venv -r requirements.txt`. With conda: `conda env create -f environment.yml && conda activate atf-comments` (Python 3.12, then the same `requirements.txt`). Open `notebooks/label.ipynb` in Jupyter Lab and pick the "Python 3 (ipykernel)" kernel from this environment. Run the tests with `python -m pytest` and the linter with `ruff check`; its settings are in `pyproject.toml`. The BERT model needs torch and transformers on top of that: `pip install -r requirements-bert.txt`. Nothing else uses them.

## Run it from a fresh clone

These commands rebuild every number in `results/`. They need the data files, so install git-lfs first (see Setup). The LLM's predictions are rebuilt from its saved answers, so no key and no paid run are needed.

```bash
unzip data/online_sales_0266.zip -d data
unzip data/frozen_text.zip -d data
python scripts/select_for_labeling.py data/online_sales_0266.jsonl data/labeling_sheets --frozen data/frozen_text.jsonl
python -m atf_comments.agreement --split test
python -m atf_comments.adjudication final --out data/final_test_labels.csv --split test
python -m atf_comments.adjudication final --out data/final_labels.csv
python -m atf_comments.models tfidf --labels data/final_labels.csv      # the same for majority and bert
python -m atf_comments.scoring --gold data/final_test_labels.csv --pred data/predictions/tfidf_test.csv --split test
python -m atf_comments.prevalence --labels data/final_labels.csv --field stance
OPENAI_API_KEY=unused python -m atf_comments.llm_run --model gpt-6.2-astra --split test --out results
python -m atf_comments.scoring --gold data/final_test_labels.csv --pred results/llm_gpt-6.2-astra_test.csv --split test
```

The LLM runner asks for a key before it starts, so that line sets a placeholder. With the saved answers in `results/` it finds every text there and makes no API call.

In a fresh clone `data/labeling_sheets` is empty, so running the sampler there is safe. The finished sheets live in `data/pilot_originals` and `data/main_labels` and are not touched. BERT needs `requirements-bert.txt`.

## Layout

| Path | What it is |
| --- | --- |
| `scripts/pull_comments.py` | Downloads every comment from the Regulations.gov API into `data/online_sales_0266.jsonl`. Only needed to refresh the export, since the tracked copy already has everything. Needs `REGULATIONS_GOV_API_KEY` in the environment. The key allows 1,000 requests per hour and the script paces itself to stay under that. |
| `scripts/select_for_labeling.py` | Reads each comment's frozen text (`--frozen`, unzipped from `data/frozen_text.zip`), leaves out quarantined submissions, groups comments into template families (copy-paste near-duplicates, including cut-down or extended copies of a letter, then reworded campaign letters such as the August 5 privacy letters), draws the 300 distinct texts, assigns train, dev and test by family, and writes a pilot sheet and a main sheet per person. |
| `scripts/extract_attachments.py` | Extracts text from `data/attachments.zip` into `data/attachment_text.jsonl`, one row per comment. Needs `pdftotext` and `pdftoppm` (Poppler) and `tesseract` installed (`brew install poppler tesseract`). Rows with `ocr` true come from images and contain OCR errors, so a person has to check them against the original before they are coded. |
| `notebooks/check_ocr.ipynb` | Shows each OCR'd attachment as the original image beside its text so a person can correct the OCR. It highlights suspicious spots in a preview (orange for items listed in `data/ocr_review_hints.json`, yellow for unfamiliar words and stray symbols). Each attachment gets a status (OCR is right, I corrected it, or part is unreadable with a note), saved to `data/ocr_corrections.jsonl`; the OCR output is left untouched. |
| `scripts/freeze_text.py` | Builds the text that gets coded: the comment body plus its attachment text (person-corrected for OCR files, `#` ligature errors fixed, zero-width characters removed, an attachment that repeats the body left out), and groups submissions whose frozen text is identical. Writes `data/frozen_text.jsonl` with one row per distinct text. Run it as `python3 scripts/freeze_text.py data/online_sales_0266.jsonl data/attachment_text.jsonl data/ocr_corrections.jsonl data/frozen_text.jsonl` (without `-I`, since it imports `select_for_labeling`). |
| `notebooks/label.ipynb` | Labeling interface. Shows one comment at a time, checks it against the codebook and saves to your sheet after each one. |
| `atf_comments/labels.py` | The codebook's 8 fields and label lists (the notebook's options come from here) and readers for the sheets, final labels and predictions. |
| `atf_comments/validate.py` | Checks an annotation against the codebook contract: allowed labels, none disclosed on its own, a word-for-word quote for every label, the required notes and N/A. `python -m atf_comments.validate SHEET.csv` checks a whole sheet. |
| `atf_comments/scoring.py` | Scores model predictions against the final test labels, with bootstrap intervals that resample template families. |
| `atf_comments/agreement.py` | Agreement on the original double-coded ratings, for the pilot or the test overlap: Krippendorff's alpha, and for each label the positive counts, the 2 x 2 cells, raw, positive and negative agreement, plus the SAFETY and LEGAL rollups (codebook section 7.3). An undefined metric is written as null. |
| `atf_comments/adjudication.py` | Adjudication of the double-coded texts (codebook section 7.2). Gives every decision the two reads leave open to the person who did not read that text, writes a log and a reading file per person, and builds the final labels from the filled logs. It writes nothing while a decision is still open. |
| `notebooks/adjudicate.ipynb` | Adjudication interface. Shows a person the texts they break ties on, one at a time, and saves their log after each one. |
| `atf_comments/prevalence.py` | How common each stance, argument or role is across all 3,582 submissions, estimated from the labeled sample in three views (every submission, every distinct text, every template family) with 95% bootstrap intervals. Needs the final labels and the coded family sheet (`data/family_labels/labeler_family_base.csv`, or `--families`), which holds the base label of each template family that has identical copies (11 of the 18). The other 7, where every wording is different, are estimated from their sampled variants and need no base label. The intervals are percentile bootstraps and run a few points optimistic in simulations on this population (about 92 to 97% coverage for a nominal 95%). Texts under 15 words were never sampled, so the estimate covers the rest and reports bounds for them. |
| `atf_comments/llm_prompt.py` | The zero-shot prompt in `atf_comments/prompts/`, its JSON output format, and the parser that checks a response and turns it into a prediction row. |
| `atf_comments/dataset.py` | What the models read: each sampled text's frozen text, and the train and dev labels (the primary reads, or the final labels with `--labels`). Test labels are never used here. |
| `atf_comments/models.py` | The majority baseline, TF-IDF with logistic regression, and BERT. Picks C on dev and writes dev and test predictions. |
| `atf_comments/bert.py` | The BERT model's two parts: frozen BERT embeddings (long texts are read in 512-token chunks, so nothing is cut off) and the one-layer PyTorch classifier trained on them. |
| `atf_comments/llm_run.py` | Sends the prompt and each sampled text to an OpenAI-style chat API, keeps the raw responses so a rerun only pays for new texts, and writes a predictions file and a short run record. |
| `atf_comments/redact.py` | Takes emails, phone numbers, web addresses, street addresses and signature names out of a comment before it is sent to a model, and writes a file for a spot check. |
| `results/` | The numbers reported in Results: agreement, model settings and scores, the LLM run records and the prevalence estimates, plus the LLM's saved answers and prediction files. |
| `tests/` | Checks that the sheets follow the workflow plan, that reworded letters end up in one family, that the 16 codebook examples (G01 to G16, in `tests/fixtures/`) pass the validator, that the scoring and alpha are right, and that the models train on train and dev labels only. |
| `data/` | `online_sales_0266.zip` is the full comment export (3,584 comments, 0.9 MB) and is stored in Git LFS, so nobody has to re-run the download. Unzip it in place (double-click, or `unzip data/online_sales_0266.zip -d data`). `attachments.zip` holds the 62 attachment files for 41 comments (11 MB) and the link list. Regulations.gov blocks scripted downloads of attachments, so this copy is the only practical source. Unzip it the same way. `pilot_originals/` and `main_labels/` hold each person's finished labeled sheets, `family_labels/` holds the coded base wording of the template families, and `adjudication/` holds the adjudication logs. All of these are in Git LFS. The working sheets in `labeling_sheets/` and everything else here are not tracked. `frozen_text.zip` is the text that gets coded (see `scripts/freeze_text.py`), 2,559 distinct texts, and `ocr_corrections.jsonl` holds the person-reviewed OCR text it uses; unzip the former the same way. |

## Labeling

Each person has two sheets in `data/labeling_sheets/`: `labeler_<name>_pilot.csv` (10 primary and 10 second reads) and `labeler_<name>_main.csv` (90 primary and 20 second reads, in batches main1 to main3). Label the pilot first; the main sheet is a separate file so it can stay blind while the pilot is compared. Set `PART` in the notebook to switch. Do not look at anyone else's sheet while labeling. `assignments.csv` in the same folder holds the split and reader for every text and is kept by whoever runs the sampling.

Each row gets the codebook's 8 fields: `stance`, `arguments`, `arguments_evidence`, `professional_roles`, `personal_roles`, `demographics`, `roles_evidence` and `notes`. Multi-label cells are joined with `;`, evidence entries look like `[label]: "exact words"` joined by ` || `, and empty evidence is `N/A`.

From each template family that has non-identical wordings, the sampler also draws 10 of them (for the four big families, which go to train) or 2 (for the rest) into the 300. Each is coded on its own text and a family always stays in one split. Texts over 2,500 words are not cut, and none are in the pilot. They are dealt out so each person gets about the same number of words of them to read. Regenerating the sheets overwrites everyone's labels, so run `select_for_labeling.py` only before labeling starts: `python scripts/select_for_labeling.py data/online_sales_0266.jsonl data/labeling_sheets --frozen data/frozen_text.jsonl`. The default seed reproduces the current sheets. It also writes `template_clusters.csv` (families of 5 or more comments, each shown as its base wording, the exact text sent most often) and `reworded_families.csv` (what the reworded-letter pass joined, for a check by hand). `population.csv` lists every submission with its family, exact-text group and stratum, for the prevalence estimates.

## Models

Run these from the repo root once some train texts are labeled. They read the frozen text and the primary reads in the finished sheets (`data/pilot_originals` and `data/main_labels`; `--sheets` names other folders), and they write to `data/predictions`, never to a sheets folder.

```bash
python -m atf_comments.models majority
python -m atf_comments.models tfidf
python -m atf_comments.models bert                      # needs requirements-bert.txt
python -m atf_comments.models tfidf --labels data/final_labels.csv   # train on the final labels (any of the three)
python -m atf_comments.llm_run --model MODEL --pilot    # needs OPENAI_API_KEY in the environment
```

With `--labels`, the train and dev labels come from the final label file (see Adjudication and final labels), so a text whose two reads differed trains on the decided labels. The file's test rows are dropped before anything uses them.

No model is fixed in the code, so the choice can wait and models can be swapped. The trained models are listed by name in `FEATURES` in `atf_comments/models.py`, and another one is a class with `fit` and `transform` plus one more entry there. The LLM is whatever `--model` names. `--url` points the run at another provider or a local server that takes OpenAI-style chat requests, and `--key-env` names the environment variable that holds its key. Every output file carries the model's name, so runs from different models sit side by side and are scored the same way. Each LLM run also writes `<name>_<part>_run.json` with the model asked for, the model name the API answered with, the date, the prompt id and the token counts.

The LLM never gets a comment as it was written. `atf_comments/redact.py` first replaces emails, phone numbers, web addresses and street addresses with placeholders such as `[REDACTED_EMAIL]`, and it replaces a name where the author signs or introduces themselves with `[REDACTED_NAME]`. Credentials, job titles and business names stay, because they can be the only place a role is disclosed. The model's quotes are checked against the redacted text. Names are found by rules, so read a sample before a run. `python -m atf_comments.redact --split dev --sample 30` writes `data/predictions/redaction_check_dev.csv` with what was removed and the redacted text. The trained models read the frozen text as it is, since it never leaves the machine.

The BERT model reads each text with `bert-base-uncased`, which is never trained. The first run downloads it from Hugging Face (about 420 MB). A text's embedding is the mean over every token. BERT reads 512 tokens at once, so the 45 sampled texts longer than that are read in chunks and nothing is cut off. Reading all 300 texts takes about a minute on a CPU. The classifier is one linear layer trained in PyTorch on the same loss, with the same C, as the TF-IDF model's logistic regression, so the two models differ only in how they read the text. When BERT loads it lists its pretraining heads as unexpected keys. This model does not use them. To try another encoder, change `encoder` in `atf_comments/bert.py`.

Each trained model writes `<model>_dev.csv` (from a model that saw train only), `<model>_dev_scores.json`, `<model>_test.csv` (refit on train and dev) and `<model>_settings.json`. Test labels are not used in training or tuning. Score the test file with the scoring command below once the final test labels are released. Each family counts once in training, because many train texts are variants of a few template letters (`--each-text` turns that off). The LLM run takes `--pilot` or `--split`, and a response it still cannot read after three tries is written as no discernible stance and counted in the log.

## Adjudication and final labels

Nobody's sheet changes after it is pushed. Where the two reads of a text differ, the decision goes to the third coder, the person who did not read that text. The final label is then the one two of the three chose, and everyone can work on their own time. Each person has a log, `data/adjudication/adjudication_<name>.csv`, with one row per decision: the stance, or one label that only one of the two readers selected.

To do yours, open `notebooks/adjudicate.ipynb`, set `PERSON`, run both cells and go through your texts. Each screen shows one text with the quote of the reader who chose the label highlighted, and it does not say who chose what. Each decision is a question with three buttons. Yes means the label applies, so you side with the reader who chose it and it goes in the final labels. No means it does not apply, so it stays out. Not sure marks the decision `discuss`, and it stays open until the team settles it. A stance question shows the two stances the readers chose. The label's definition from the locked prompt is under each question. You also pick the part of the codebook you used, from a menu of the sections and lock items for that kind of label (the `RULES` list in `atf_comments/adjudication.py`), with Other for anything that is not listed. The log is saved after every text. Push your log when the notebook says you are done. `reading_<name>.md` has the same texts for reading outside the notebook.

```bash
python -m atf_comments.adjudication packet                                               # the logs and reading files, once
python -m atf_comments.adjudication final --out data/final_test_labels.csv --split test  # the 60 test texts
python -m atf_comments.adjudication final --out data/final_labels.csv                    # all 300 texts
```

The notebook fills in four columns of the log, and they can also be typed by hand. `final` is a stance on a stance row, and `yes` (the label is in the final labels) or `no` on a label row. `supporting_quote` is the words in the comment that settle it, `rule_cited` is the codebook rule that was applied, and `decided_by` is who decided. A text's final labels are its one read when it was read once, the shared labels when its two reads agree, and the logged decisions where they differ. `final` prints how many decisions are still open per log and writes nothing until there are none. `packet` never overwrites a log that is already there, and `packet --by pair` writes one log per pair, for settling decisions on a call.

## Agreement and scoring

Run these from the repo root. Agreement reads the finished sheets (`data/pilot_originals` and `data/main_labels`) by default, both take `assignments.csv` from `data/labeling_sheets`, and a row counts as rated once its stance is filled in. Prevalence also reads `population.csv` from that folder and the coded family sheet. A family's base wording is coded once, like any comment, and the label stands for every identical copy. The sheet is a labeling sheet with one row per family (`comment_id` is `family_<cluster_id>`), so it opens in `notebooks/label.ipynb` with `PERSON = "family"` and `PART = "base"`.

```bash
python -m atf_comments.agreement --pilot                # alpha on the pilot overlap
python -m atf_comments.agreement --split test           # alpha on the original test ratings, before adjudication
python -m atf_comments.prevalence --labels FINAL_LABELS.csv --field stance   # share of all submissions, with intervals
python -m atf_comments.scoring --gold FINAL_TEST_LABELS.csv --pred PREDICTIONS.csv --split test --out results.json
```

Prediction files use the same `comment_id` and 8 label columns as the sheets. Scoring counts each test text once and reports macro F1, per-label precision, recall, F1 and support, micro F1 for arguments, the stance confusion matrix, label counts, and 95% bootstrap intervals over template families. It also scores the SAFETY rollup (a text with any of safety, screening, background checks or identity verification) and the LEGAL rollup (rights or legal authority), which are computed from the argument labels with no extra coding. Roles also get a dealer, other role or no role grouping from the professional and personal buckets (demographics are left out), and a comment that discloses dealer and another role counts as dealer. `python -m atf_comments.llm_prompt` prints the prompt.
