# Owner-run nonclinical smoke harness

Run only the synthetic suite here with Python 3.12 on Linux. No dependencies or external services are needed.

```sh
umask 077
python3 -I -B test_score_blind.py
```

The fixture supplies two training assignments, a varying feature and a constant feature. The centered unit-penalty fit has slopes 2/3 and 0 for each output. Four identical groups of three test assignments yield respective sums of per-assignment masked squared losses 5/2 and 7/2. Therefore the expected means are 5/6 and 7/6 with difference −1/3. Twelve assignments contribute twenty measured values. Ignore unmeasured entries. Never invent measured zeros.

## Containment and commitment

This is a fixed transfer baseline with multivariate outputs. The owner must independently authorize a nonclinical use and freeze the analysis and failure policy first. The scope is complete train outcomes and at least ten independent, equally weighted test assignments. Each has at least one observed output. The single contrast is ridge minus training mean MSE averaged across measured dimensions within each assignment, then across assignments. Negative favors ridge. The interval takes order statistics 50 and 1950 from 2,000 paired assignment resamples using Python seed 42. Fixed-fit uncertainty omits training and shared-control dependence. No grouped or stratified inference is supported. Do not use on dependent rows without a new protocol.

Before modeling the owner must verify scope, exposure and backup inventory, actual biological identities, synonym, family, episode, control, study and split disjointness as required, masking, assignment order and coverage. Keep the secret mapping and all protected artifacts outside the development environment. A slot is a sequential opaque token and cannot establish biological independence. Only approved descriptors and training responses may enter the allowlisted input. Avoid indirect identifiers and response-derived descriptors. Use an immutable reviewed software image and record its digest privately along with the input versions, analysis commit, sealed code, prediction artifacts and owner approval. The manifest binds interpreter bytes, version, platform and scorer script, but cannot attest the complete image. The owner must check that separately.

Use separate offline development and scoring machines with no credentials, connectors, alternate data routes, symlinks, unreviewed mounts or other writers. Require a trusted local filesystem with exclusive creation and durable synchronization. Private directories must be owner-only mode 0700. File checks cannot establish administrative isolation or defend against an administrator changing the receipt or restoring storage. No blind study has run. Stop if realistic isolation or prior exposure remains uncertain.

## Files

Use ASCII comma-separated text with a header, LF termination and exact ordering. Column suffixes start at 0. Each input file is limited to 128 MiB. The development directory contains only the following three files.

* In `plan.json`, set scope to `synthetic` or `owner_nonclinical`, seed to 42, alpha to 1, metric to `masked_mse` and contrast to `ridge_minus_mean`. Supply integer train (2–4096), test (10–4096), features (1–16) and outputs (1–16384). Combined rows times outputs must be at most 4 million and train times features times outputs at most 60 million.
* In `train.csv`, use slot, then all x columns, then all y columns. Training slots start at T000000. All numbers must be finite with magnitude at most one million.
* In `queries.csv`, use slot followed only by x columns. Evaluation slots start at Q000000. Within each table increment by one with no gaps.

The following commands are an owner-only template. Use a fresh private parent. The two scoring commands refer to a fresh verified copy of the sealed bundle on the owner machine.

```sh
set -eu
umask 077
python3 -I -B score_blind.py prepare_development source bundle
python3 -I -B score_blind.py predict_frozen bundle
# Owner verifies sealed bundle and installs the private approval independently.
python3 -I -B score_blind.py check_commitment bundle owner
# Run once after approval and custody checks.
python3 -I -B score_blind.py score_blind bundle owner
```

The bundle adds `fit.json`, `predictions.csv` and `manifest.json`. Keep these private. The prediction columns are slot followed by ridge columns and mean columns. In a dedicated owner directory, independently create `index.csv` with only the slot column from approved assignment order, and `labels.csv` with slot, all y columns, then matching m mask columns. Mask 0 requires an empty y. Mask 1 requires a valid numeric y. Before development can access the permitted subset, privately pin the owner index and label bytes in isolation. Never use the test helper to confer approval. Review the bundle against the previously allowed subset and protocol, then supply owner-only `approved.json` with lowercase SHA-256 values for manifest, index and labels over exact file bytes, and literal true booleans for eligible, isolated and network_disabled. These are owner attestations. Record the first verified commitment time and all access events in the private custody log. No timestamp service or independent custodian is included.

The evaluator rechecks the commitment and owner index before creating ATTEMPT. It verifies label bytes and row identities only after opening. The marker consumes the attempt even on failures. Inspect private `events.jsonl`, ATTEMPT and any FAILED file before reviewing `aggregate.json`. An interrupted run may leave a marker without a terminal event. Do not retry, restore, bypass or remove the marker. Treat any later owner correction as post hoc. Terminal output is only OK or REJECT. No automatic export.
