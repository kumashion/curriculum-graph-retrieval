# Results

`frozen/english_personalization_v3/` is the immutable evidence bundle behind
every number in the paper. `MANIFEST.json` records the SHA-256 hash of each
file, and `.gitattributes` keeps git from rewriting their line endings. Verify
the bundle from the repository root with:

```bash
python -m experiments.freeze_v3_round2 --verify results/frozen/english_personalization_v3
```

Do not edit files inside the bundle; any change makes verification fail.
The one field changed for this public release, and the hashes updated with it,
are listed under "Notes on this release" in the top-level README.
Scripts write new working outputs to other directories under `results/` and to
`runs/`, which git ignores.
