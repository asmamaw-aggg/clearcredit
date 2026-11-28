# Data

Dataset: [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (Kaggle). Home Credit lends to people with little or no credit history.

Only `application_train.csv` (about 159 MB, 307,511 rows) is used. The data is not committed to this repo and is subject to the competition's terms.

## Download

1. Create a Kaggle account and accept the competition rules on the competition page.
2. Get an API token (Kaggle account settings) and save it as `~/.kaggle/kaggle.json`.
3. From the project root:

```bash
kaggle competitions download -c home-credit-default-risk -f application_train.csv -p data/raw
unzip -o data/raw/application_train.csv.zip -d data/raw
rm data/raw/application_train.csv.zip
```

Or download `application_train.csv` in the browser from the competition's Data tab and place it in `data/raw/`.

## Check

```bash
python -m src.clearcredit.data
```

Expected: a train split of 246,005 rows and a test split of 61,502 rows, both with a default rate of 0.0807.
