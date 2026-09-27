# AOFT Part 1 execution summary

- Starting Git commit: `9535247`
- Ending working tree: uncommitted by policy; see `git_status.txt`.
- Data tasks completed: 19/19.
- Data tasks blocked: none.
- Pilot results: 12/12 validated.
- Hyperparameter strategy: paper-fixed final-epoch validation selection, with a frozen expanded original-grid subset for 11 audited pairs; test data excluded.
- Tuning runs completed/failed/incomplete: 196/0/9.
- Final runs completed/failed-or-incomplete/blocked: 76/0/0.
- Final validation: `PASS`.
- Test leakage check: `PASS`.
- >5-point paper discrepancies: 14.
- Automatic corrections: see `../overnight/corrections_log.jsonl`.
- Infrastructure failures: see `logs_index.json` and the corrections ledger.
- Remaining blockers: {"external": {}, "missing_runnable_data": [], "missing_runnable_experiments": 0}.

## Exact next commands if incomplete

`squeue -u $USER`

`sacct -j 1792330,1792331,1792332,1792356,1792357,1792361,1792364,1792368,1792393,1792395,1792398,1792432,1792440,1792672,1792680,1792716,1792726,1792734,1792736,1792739,1792780,1792790,1792803,1792827,1792947,1792956,1792992,1792997,1793022,1793025,1793029,1795264,1796271,1796652,1823613,1823673 --format=JobID,JobName,State,Elapsed,ExitCode,NodeList`

`.venv/bin/python -m scripts.part1_evaluate --aggregate`
