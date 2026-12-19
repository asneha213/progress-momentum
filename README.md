# Goal-switching fMRI — manuscript code

Analysis code for the manuscript, from fMRIPrep outputs to figures and tables.

## Organization

| Folder | Contents |
| --- | --- |
| `data/` | Participant behavioral records and task designs ([guide](data/README.md)) |
| `analysis/` | Behavioral fits, comparisons, and Figure 3 plots |
| `analysis/src/` | Models, trial tables, and behavioral measures |
| `fmri_analysis/` | Events, first/group GLMs, caches, neural figures, and Tables 1–2 |
| `fmri_analysis/batch/` | Cluster job launchers |
| `fmri_analysis/bms/` | MATLAB/SPM model comparisons |
| `papers/…/scripts/` | Figure-label finishing; inputs are in the adjacent `figures/` folder |
| `tools/manuscript_bundle/` | Code and cache organization tools |

## Reproduce

1. Download the repository and open [README.html](README.html) locally.
2. Follow its figure/table rows: **scripts → required caches/GLMs → outputs**.
3. Use the included behavioral data; set local/server paths for fMRIPrep outputs, model fits, and ROI assets.

The HTML guide gives execution order and cache locations. This repository includes behavioral records for the 29 manuscript participants. It does
not include fMRI images, fitted GLMs, or analysis caches; fMRIPrep must
already have been run. Dependencies vary by stage (Python, FSL, MATLAB/SPM).

[Cache copying instructions](tools/manuscript_bundle/CACHE_README.md) ·
[Detailed pipeline notes](tools/manuscript_bundle/README.md)
