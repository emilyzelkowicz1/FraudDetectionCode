import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42 #fixed seed
NAMES = ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]

def load_and_clean(path="data/raw/paysim.csv"):

    df = pd.read_csv(path, nrows=1_048_575) #first 1,048,575 rows
    assert df.isna().sum().sum() == 0 #check that therre are no missing values

    #drop IDs as they are not relevant and its own fraud flag as that is what we are classifying
    df = df.drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"])

    #replace the increasing hour counter with hour of day
    df["hour"] = df.pop("step") % 24

    #one hot encode transaction type
    #replace type column with one-hot encoded columns for each type (5 columns)
    return pd.get_dummies(df, columns=["type"], dtype=int)

def split(df):
    #split into X (first 11 columns) and y (12th column)
    X, y = df.drop(columns="isFraud"), df["isFraud"]

    #split 60% for train and 40% is the rest
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    #split the remaining 40% into 20% validation and 20% test
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test

#these splits are saved to disk as parquet files so that they can be loaded quickly without having to reprocess the raw data each time
def load_splits(folder="data/processed"):
    #list of 6 tables in the same order as the NAMES list, goes through each name in NAMES
    parts = [pd.read_parquet(f"{folder}/{n}.parquet") for n in NAMES]

    #pairs each name with its table
    #tuple returns all 6
    return tuple(p["isFraud"] if n.startswith("y") else p for n, p in zip(NAMES, parts))

if __name__ == "__main__":
    parts = split(load_and_clean())
    for name, part in zip(NAMES, parts):
        pd.DataFrame(part).to_parquet(f"data/processed/{name}.parquet")
        if name.startswith("y"):
            print(f"{name}: {len(part):,} rows, {part.sum()} frauds")