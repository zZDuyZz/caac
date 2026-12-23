# Extended version

`caac_extended.pdf` is the paper with its full appendix. Its main text is that of the submitted paper; its appendix has the same sections as the submitted one and keeps every table, the predictions of every run, and the checks that the submitted appendix shortens.

`main_full.tex` is its source. With the submitted `main.tex` next to it,

```bash
python support/check_claims.py main.tex support/extended/main_full.tex
```

checks that each of the 378 numbers is recomputed from the result files and that its sentence occurs in the paper or in the extended version.
