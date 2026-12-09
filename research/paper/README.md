# Paper draft (English, 20 pages incl. references and appendix)

- `paper.tex` → `paper.pdf`: build with `pdflatex paper.tex` (run twice)
- `figs/`: 10 figures, built by `python make_figs.py`
- `exp/`: experiments run for the paper
  - `forget.py`: DF4 forgetting factor
  - `gates.py`: gates × Kelly, and time × price
  - `extra.py`: baselines and favourite–longshot bias
- `CLAIMS.md`: maps each number to its source file
- Every script writes only inside `review/paper` (see `guard.py`)
