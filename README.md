# Goal-switching fMRI — manuscript code

Analysis code for the manuscript, from fMRIPrep outputs to figures and tables.

## Organization

| Folder | Contents |
| --- | --- |
| `analysis/` | Behavioral fits, comparisons, and Figure 3 plots |
| `analysis/src/` | Models, trial tables, and behavioral measures |
| `fmri_analysis/` | Events, first/group GLMs, caches, neural figures, and Tables 1–2 |
| `fmri_analysis/batch/` | Cluster job launchers |
| `fmri_analysis/remote/` | MATLAB/SPM model comparisons |
| `papers/…/scripts/` | Figure-label finishing; inputs are in the adjacent `figures/` folder |
| `tools/manuscript_bundle/` | Code and cache organization tools |

## Reproduce

1. Download the repository and open [README.html](README.html) locally.
2. Follow its figure/table rows: **scripts → required caches/GLMs → outputs**.
3. Set local/server paths and provide the required behavioral data, fMRIPrep outputs, and ROI assets.

The HTML guide gives execution order and cache locations. This repository does
not include participant data, fitted GLMs, or analysis caches; fMRIPrep must
already have been run. Dependencies vary by stage (Python, FSL, MATLAB/SPM).

[Cache copying instructions](tools/manuscript_bundle/CACHE_README.md) ·
[Detailed pipeline notes](tools/manuscript_bundle/README.md)
