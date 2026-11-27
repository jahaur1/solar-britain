Run this from the repository root after `pip install -r v2/requirements.txt`.

Place the competition files at data/train.csv and data/test.csv.

```bash
python v2/code/v2_gbdt.py --mode test --models lgb_et_l1,lgb_huber,cat_mae --outdir v2/run/test
python v2/code/v2_seq_nn.py --mode test --epochs 50 --outdir v2/run/test
python v2/code/v2_ensemble.py --mode test --models lgb_et_l1,lgb_huber,cat_mae,seq_nn_clamped --test-dir v2/run/test --out v2/run/submission_v2.csv
```
