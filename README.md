Run this from the repository root after `pip install -r code/requirements.txt`.

Place the competition files at data/train.csv and data/test.csv.

```bash
python code/reproduce_submission.py --train data/train.csv --test data/test.csv --out run/submission.csv --workdir run/models --workers 2
```

v2 uses `v2/requirements.txt` and the same data files.

```bash
python v2/code/v2_gbdt.py --mode test --models lgb_et_l1,lgb_huber,cat_mae --outdir v2/run/test
python v2/code/v2_seq_nn.py --mode test --epochs 50 --outdir v2/run/test
python v2/code/v2_ensemble.py --mode test --models lgb_et_l1,lgb_huber,cat_mae,seq_nn_clamped --test-dir v2/run/test --out v2/run/submission_v2.csv
```
