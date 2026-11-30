# Paper draft

LaTeX source of the course report. It covers two scenarios: *equipped*, whose pipeline is on `main` and `masked-inputs-pilot`, and *forest*, whose pipeline is on this branch. `main.pdf` is the latest build.

## Build

```
cd paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

On MiKTeX, add `--disable-installer` to each `pdflatex` call so a missing package stops the build instead of downloading. The draft only uses common packages: mathptmx, booktabs, multirow, caption, subcaption, enumitem, microtype, tikz, placeins, natbib and hyperref.

## Figures

- `figures/fig_*.pdf`: `python scripts/make_paper_figures.py` from the repo root, run inside WSL. It reads the tracked tables in `results/`. The trace and error figures also need the local test predictions from `scripts/export_predictions.py`.
- `figures/mask.png`: `python scripts/figure_mask.py` (a pilot frame).
- The pipeline diagram is TikZ code inside `main.tex`.

## Before submission

- Orange `[verify: ...]` notes (`\verify{...}` in `main.tex`) mark statements about the equipped scenario's pipeline to confirm. Remove them all once checked.
- If the course asks for an author-contributions statement, it should say who built and ran each scenario's pipeline.
