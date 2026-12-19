# Behavioral data

**29 manuscript participants · 6 runs each · 2 task-design sessions**

```text
behavioral/
  scan_010_behavior/
    main_task_session_1.json
    main_task_session_2.json
    sub-10_run-1_data.pkl
    sub-10_run-1_run_data.pkl
    … runs 2–6
  … remaining participants
```

| File | Contents |
| --- | --- |
| `main_task_session_*.json` | Task design: blocks, resource probabilities, key mappings, and jitter |
| `sub-*_run-*_data.pkl` | Recorded trials: choices, outcomes, response times, task state, and run timing |
| `sub-*_run-*_run_data.pkl` | Run-end resource counts, goal progress, and score |

Study IDs are numeric pseudonyms. Included IDs are 10–42 excluding 22, 23, 27,
and 40. Original folder suffixes are replaced with `behavior`; file contents
are unchanged. Practice sessions and excluded participants are not included.

The Python pickle files contain built-in dictionaries, lists, and scalar
values. The JSON task designs can be read directly with `json.load`.
[manifest.json](manifest.json) lists every file, size, and SHA-256 checksum.

## Use

The behavioral and imaging data loaders use this folder automatically.
`fmri/subject_data` is a relative symlink here for figure scripts with the
original layout. To use another copy, set `GOAL_SWITCHING_BEHAVIOR_ROOT`;
encoding-analysis commands also accept `--behavior-root`.

These are behavioral task records, not fMRI images. Imaging derivatives,
fitted models, and generated analysis caches must be supplied separately.
