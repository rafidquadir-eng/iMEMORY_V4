## A549 transfer sensitivity on the exposed 58-feature panel

Reuse the Broad Cell Painting Gallery RoSETTA LINCS-Pilot1 A549 pairing and plate-first sensitivity from review 20261223T064711Z. Source checksums and negative-control correction are enforced by the earlier reader. No reserved samples. The full 1,212-feature failure stands.

All five fully purged folds matched an independent reconstruction. The 12 training expression PCs captured 33.2–35.9% of standardized response variation. Each training permutation reassigned every expression profile within a Cell Painting plate component. This can retain batch structure. The comparison predicts all 978 standardized outputs from held-out morphology. It averages squared errors across initializations, without ensembling predictions. Each delta is the row model's MSE minus the named reference. Intervals are 2.5th and 97.5th percentiles of paired chemical-component resamples with predictions fixed. They omit plate dependence, fitting uncertainty and adjustment for comparisons.

Partial sharing reduced pooled MSE relative to ordinary Cell Painting ridge, with a small reversal in at least one fold. Shuffling worsened the partial model in every fold. PC ridge and PLS had lower pooled MSE than partial sharing. Intervals comparing partial with PC ridge, PLS and fully joint sharing each included zero. These results support further testing of paired transfer. They establish no specific advantage for partial sharing. The panel-wide feature filter, upstream processing and post-hoc design limit inference. Duration equivalence and full stereochemistry remain unresolved.

The first execution stopped on strict floating-point equality after averaging five identical private-only losses. The check now compares every seed separately to the mean control, exactly, and retains the identical value. All five old controls matched within 1e-10. Both full replays produced identical tables.

Run `python src/paired_transfer.py "$PILOT" "$OUT/cross"` using the prior environment and replicate directory, a fresh destination, one BLAS and OpenMP thread and PYTHONHASHSEED=42.
