# Weights (not included in the code ZIP)

Use `python -m scripts.fetch_checkpoints --folds 0` from project root,
or pass `--source <existing model ZIP or folder>`. To get all five:
`python -m scripts.fetch_checkpoints --folds 0 1 2 3 4`.
The manifest includes the SHA-256, size and saved epoch for every official
checkpoint from the previous Kaggle experiment. Weights are ~140 MB each.
