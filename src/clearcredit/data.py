"""Load the raw data and create a reproducible train/test split."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.clearcredit import config as c


def load_raw() -> pd.DataFrame:
    """Read the raw applications file and drop rows with unknown gender.

    The 4 'XNA' rows cannot be used in the gender fairness audit.
    """
    df = pd.read_csv(c.TRAIN_FILE)
    return df[df[c.SENSITIVE_COL] != "XNA"].reset_index(drop=True)


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split so train and test keep the same default rate."""
    train_df, test_df = train_test_split(
        df,
        test_size=c.TEST_SIZE,
        stratify=df[c.TARGET_COL],
        random_state=c.RANDOM_SEED,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


if __name__ == "__main__":
    train_df, test_df = split_data(load_raw())
    for name, part in [("train", train_df), ("test", test_df)]:
        rate = part[c.TARGET_COL].mean()
        print(f"{name}: {part.shape}, default rate {rate:.4f}")
