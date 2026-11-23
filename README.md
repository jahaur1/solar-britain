Run this from the repository root after `pip install -r code/requirements.txt`.

Place the competition files at data/train.csv and data/test.csv.

```bash
python code/reproduce_submission.py --train data/train.csv --test data/test.csv --out run/submission.csv --workdir run/models --workers 2
```
