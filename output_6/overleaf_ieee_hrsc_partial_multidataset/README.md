# IEEE Overleaf Package

This folder is an Overleaf-ready IEEE manuscript package built from the
current HRSC2016 results and figures in `output_6`.

## Included Files

- `main.tex`: main IEEEtran manuscript source
- `figures/`: figures referenced by the manuscript
- `tables/`: exported table source files copied from `output_6/tables`

## Current Scope

- `HRSC2016` sections are filled using the current runtime-aware results.
- `Dataset II` and `Dataset III` sections are intentionally left blank.
- The manuscript is written to match the current evidence level:
  - strongest claim: frozen decoupling
  - KD: supportive but not dominant
  - RE: theory-motivated, runtime-audited, branch- and optimization-dependent

## Compile

On Overleaf:

1. Upload the entire folder.
2. Set the main file to `main.tex` if needed.
3. Compile with pdfLaTeX.

Locally:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Notes

- The current manuscript intentionally preserves the experimental repository
  protocol in which HRSC2016 validation and test both use
  `ImageSets/test.txt`.
- The main table excludes legacy probe-off RE rows that were later identified
  as runtime-inactive. Their source files remain available in `tables/` for
  semantic auditing.
