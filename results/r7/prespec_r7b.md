# Amendment to prespec_r7 (round 7b) (final, written 2026-11-30 06:09 CST)

Written and hashed before any ho7 label is read and before any ho7 score exists locally. It changes ONLY the loader of the optional
secondary DataSentinel scores in code/r7/confirm7.py; everything else in results/r7/prespec_r7.md (sha256_r7 ad3aa3705563b5c8...,
2026-11-30 06:09:43) stays as fixed there, including the primary family P1-P3.

DataSentinel file format: results/r3/datasentinel/ho7_<source>.json is a flat JSON dict {item_id: score} (float; higher = more
suspicious), written by the DataSentinel helper only when a whole set is done (the loader still also accepts {ids, score}).
Item ids missing from a file get the lowest DataSentinel score of that source. DataSentinel is used (raw score, as a single secondary
detector) only if the files of all six ho7 sources exist at run time; otherwise it is reported as missing.
The prespec_r7 loader expected {ids, score} and would have dropped DataSentinel silently; this amendment fixes that.

## Artefact hashes
- code/r7/confirm7.py: bef61955fb43fe6e4c2f3659879439eeb8365c389704308bed928040ac50bbe3
- results/r7/prespec_r7.md: ad3aa3705563b5c8b0735f9b1c2aee367e6aabfe991b2668e57aa3c693acdb6e
