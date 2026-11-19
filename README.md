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
| `scripts/select_for_labeling.py` | Clusters near-duplicate comments, draws the 300 distinct texts, assigns train, dev and test by family, and writes one labeling sheet per person. |
| `notebooks/label.ipynb` | Labeling interface. Shows one comment at a time and saves to your sheet after each one. |
| `tests/` | Checks that the sheets follow the workflow plan. |
| `data/` | `online_sales_0266.zip` is the full comment export (3,584 comments, 0.9 MB) and is tracked, so nobody has to re-run the download. Unzip it in place (double-click, or `unzip data/online_sales_0266.zip -d data`). The labeling sheets and everything else here are not tracked. |

## Labeling

Each person labels the sheet `data/labeling_sheets/labeler_<name>.csv`: 100 primary reads and 30 second reads, ordered by batch (pilot, main1, main2, main3). Do not look at anyone else's sheet while labeling. `assignments.csv` in the same folder holds the split and reader for every text and is kept by whoever runs the sampling.

Regenerating the sheets overwrites everyone's labels, so run `select_for_labeling.py` only before labeling starts: `python scripts/select_for_labeling.py data/online_sales_0266.jsonl data/labeling_sheets`. The default seed reproduces the current sheets.
