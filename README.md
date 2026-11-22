# atf-comments

Code for the EN.705.641 final project (Group 2): stance, arguments and self-disclosed roles in the public comments on ATF-2026-0266, the proposed rule "Revising Non-Over-the-Counter Firearms Transaction Requirements" (RIN 1140-AB05).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

With uv: `uv venv .venv && uv pip install --python .venv -r requirements.txt`. Open `notebooks/label.ipynb` in Jupyter Lab and pick the "Python 3 (ipykernel)" kernel from this environment. Run the tests with `python -m pytest`.

## Layout

| Path | What it is |
| --- | --- |
| `scripts/pull_comments.py` | Downloads every comment from the Regulations.gov API into `data/online_sales_0266.jsonl`. Only needed to refresh the export, since the tracked copy already has everything. Needs `REGULATIONS_GOV_API_KEY` in the environment. The key allows 1,000 requests per hour and the script paces itself to stay under that. |
| `scripts/select_for_labeling.py` | Groups comments into template families (copy-paste near-duplicates, then reworded campaign letters such as the August 5 privacy letters), draws the 300 distinct texts, assigns train, dev and test by family, and writes a pilot sheet and a main sheet per person. |
| `notebooks/label.ipynb` | Labeling interface. Shows one comment at a time, checks it against the codebook and saves to your sheet after each one. |
| `atf_comments/labels.py` | The codebook's 8 fields and label lists (the notebook's options come from here) and readers for the sheets, final labels and predictions. |
| `atf_comments/validate.py` | Checks an annotation against the codebook contract: allowed labels, none disclosed on its own, a word-for-word quote for every label, the required notes and N/A. `python -m atf_comments.validate SHEET.csv` checks a whole sheet. |
| `atf_comments/scoring.py` | Scores model predictions against the final test labels, with bootstrap intervals that resample template families. |
| `atf_comments/agreement.py` | Krippendorff's alpha on the original double-coded ratings, for the pilot or the test overlap. |
| `atf_comments/llm_prompt.py` | The zero-shot prompt in `atf_comments/prompts/`, its JSON output format, and the parser that checks a response and turns it into a prediction row. |
| `tests/` | Checks that the sheets follow the workflow plan, that reworded letters end up in one family, that the 16 codebook examples (G01 to G16, in `tests/fixtures/`) pass the validator, and that the scoring and alpha are right. |
| `data/` | `online_sales_0266.zip` is the full comment export (3,584 comments, 0.9 MB) and is tracked, so nobody has to re-run the download. Unzip it in place (double-click, or `unzip data/online_sales_0266.zip -d data`). `attachments.zip` holds the 62 attachment files for 41 comments (11 MB) and the link list. Regulations.gov blocks scripted downloads of attachments, so this copy is the only practical source. Unzip it the same way. The labeling sheets and everything else here are not tracked. |

## Labeling

Each person has two sheets in `data/labeling_sheets/`: `labeler_<name>_pilot.csv` (10 primary and 10 second reads) and `labeler_<name>_main.csv` (90 primary and 20 second reads, in batches main1 to main3). Label the pilot first; the main sheet is a separate file so it can stay blind while the pilot is compared. Set `PART` in the notebook to switch. Do not look at anyone else's sheet while labeling. `assignments.csv` in the same folder holds the split and reader for every text and is kept by whoever runs the sampling.

Each row gets the codebook's 8 fields: `stance`, `arguments`, `arguments_evidence`, `professional_roles`, `personal_roles`, `demographics`, `roles_evidence` and `notes`. Multi-label cells are joined with `;`, evidence entries look like `[label]: "exact words"` joined by ` || `, and empty evidence is `N/A`.

Regenerating the sheets overwrites everyone's labels, so run `select_for_labeling.py` only before labeling starts: `python scripts/select_for_labeling.py data/online_sales_0266.jsonl data/labeling_sheets`. The default seed reproduces the current sheets. It also writes `template_clusters.csv` (families of 5 or more comments, labeled once) and `reworded_families.csv` (what the reworded-letter pass joined, for a check by hand).

## Agreement and scoring

Run these from the repo root. Both read `data/labeling_sheets` by default, and a row counts as rated once its stance is filled in.

```bash
python -m atf_comments.agreement --pilot                # alpha on the pilot overlap
python -m atf_comments.agreement --split test           # alpha on the original test ratings, before adjudication
python -m atf_comments.scoring --gold FINAL_TEST_LABELS.csv --pred PREDICTIONS.csv --split test --out results.json
```

Prediction files use the same `comment_id` and 8 label columns as the sheets. Scoring counts each test text once and reports macro F1, per-label precision, recall, F1 and support, micro F1 for arguments, the stance confusion matrix, label counts, and 95% bootstrap intervals over template families. Roles also get a dealer, other role or no role grouping from the professional and personal buckets (demographics are left out), and a comment that discloses dealer and another role counts as dealer. `python -m atf_comments.llm_prompt` prints the prompt.
