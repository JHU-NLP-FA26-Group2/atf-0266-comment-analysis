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
| `scripts/select_for_labeling.py` | Clusters near-duplicate comments, draws the 300 distinct texts, assigns train, dev and test by family, and writes a pilot sheet and a main sheet per person. |
| `notebooks/label.ipynb` | Labeling interface. Shows one comment at a time and saves to your sheet after each one. |
| `tests/` | Checks that the sheets follow the workflow plan. |
| `data/` | `online_sales_0266.zip` is the full comment export (3,584 comments, 0.9 MB) and is tracked, so nobody has to re-run the download. Unzip it in place (double-click, or `unzip data/online_sales_0266.zip -d data`). `attachments.zip` holds the 62 attachment files for 41 comments (11 MB) and the link list. Regulations.gov blocks scripted downloads of attachments, so this copy is the only practical source. Unzip it the same way. The labeling sheets and everything else here are not tracked. |

## Labeling

Each person has two sheets in `data/labeling_sheets/`: `labeler_<name>_pilot.csv` (10 primary and 10 second reads) and `labeler_<name>_main.csv` (90 primary and 20 second reads, in batches main1 to main3). Label the pilot first; the main sheet is a separate file so it can stay blind while the pilot is compared. Set `PART` in the notebook to switch. Do not look at anyone else's sheet while labeling. `assignments.csv` in the same folder holds the split and reader for every text and is kept by whoever runs the sampling.

Regenerating the sheets overwrites everyone's labels, so run `select_for_labeling.py` only before labeling starts: `python scripts/select_for_labeling.py data/online_sales_0266.jsonl data/labeling_sheets`. The default seed reproduces the current sheets.
