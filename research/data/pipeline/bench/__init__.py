"""Public-benchmark evaluation of a published calibration (RAID, MAGE, DetectRL).

    data.py     download + load each benchmark into one table (pinned revisions)
    leak.py     exact / near-duplicate overlap with our own windows (train, calib, ...)
    score.py    the app's windowing + detectors + calibration, per text
    metrics.py  AUROC, TPR at fixed FPR (benchmark thresholds and our published ones), breakdowns
    run.py      local CLI (Mac, small samples, no Modal)
    modal_app.py  the same code on rented GPUs, sharded, resumable, with a hard spend guard

See docs/research-benchmarks.md.
"""
