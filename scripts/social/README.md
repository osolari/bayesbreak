# Figures and GIFs for social media

Redrawn versions of the paper's figures for posts on X, plus three GIFs. They
are drawn on a 16:9 canvas with large type, so they read on a phone screen.

| Script | Writes (default `build/social/`, git-ignored) |
| --- | --- |
| `social_figs.py` | `figures/<name>.png`, 2000 x 1125 pixels, one per paper figure |
| `make_gifs.py` | `gif1_refit.gif`, `gif2_pooling.gif`, `gif3_methylation.gif` (1200 x 675) and their frames |

The figures and the methylation GIF read the paper's extracted figure data
(`docs/manuscripts/bayesbreak-paper/shared/figures/data/*.json`), the same
data that `scripts/figures/render.py` renders the manuscript figures from.
Nothing here computes or changes a reported number. GIFs 1 and 2 refit
simulated data with fixed seeds and are illustrations, not results.

```bash
python scripts/social/social_figs.py                  # all figures
python scripts/social/social_figs.py fig_methylation  # selected figures
python scripts/social/make_gifs.py                    # all three GIFs
python scripts/social/make_gifs.py 3                  # the methylation GIF only
```

Both scripts take `--data` (figure-data directory) and `--out` (output
directory); `make_gifs.py --no-encode` writes the frames only. Encoding the
GIFs needs `ffmpeg` on the path. The footer of every image carries the
package version from `src/bayesbreak/_version.py` and the arXiv identifier.

Style: Computer Modern (`cmr10`), black axes with a full box, ticks inside,
colours steelblue, forestgreen, crimson, goldenrod and black. `cmr10` draws
`|` as a dash, so the labels write conditioning as `$\mid$`.
