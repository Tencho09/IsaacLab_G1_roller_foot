# Upload This Package To GitHub

This zip is safe to commit to GitHub as a normal file because it is about 29 MB, below GitHub's 100 MB single-file hard limit.

Suggested repository path:

```text
release_artifacts/g1_100m_fastest_model_5499_20260607.zip
```

From a local clone of `Tencho09/IsaacLab_G1_roller_foot`:

```bash
mkdir -p release_artifacts
cp /path/to/g1_100m_fastest_model_5499_20260607.zip release_artifacts/
git checkout -b add-fastest-model-5499-zip
git add release_artifacts/g1_100m_fastest_model_5499_20260607.zip
git commit -m "Add fastest 100m model package"
git push -u origin add-fastest-model-5499-zip
```

Then open a pull request on GitHub, or merge the branch directly if that is your normal workflow.

Note: the main repository `.gitignore` ignores checkpoints, videos, logs, and assets, but this zip is not ignored when placed under `release_artifacts/`.
