import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42 #fixed seed
NAMES = ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]

def load_and_clean(path="data/raw/paysim.csv"):

    df = pd.read_csv(path, nrows=1_048_575) #first 1,048,575 rows
    assert df["isFraud"].sum() == 1142 #right file
    assert df.isna().sum().sum() == 0 #no missing values

    #drop IDs that aren't unique and its own fraud flag
    df = df.drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"])

    #replace the increasing hour counter with hour of day
    df["hour"] = df.pop("step") % 24


    #one hot encode transaction type
    return pd.get_dummies(df, columns=["type"], dtype=int)


def split(df):

    X, y = df.drop(columns="isFraud"), df["isFraud"]
    # 60% train/40% rest... then rest 20% val/20% test
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test

#use in every notebook X_train, X_val, X_test, y_train, y_val, y_test = load_splits()
def load_splits(folder="data/processed"):
    
    parts = [pd.read_parquet(f"{folder}/{n}.parquet") for n in NAMES]

    return tuple(p["isFraud"] if n.startswith("y") else p for n, p in zip(NAMES, parts))




if __name__ == "__main__":
    parts = split(load_and_clean())
    for name, part in zip(NAMES, parts):
        pd.DataFrame(part).to_parquet(f"data/processed/{name}.parquet")
        if name.startswith("y"):
            print(f"{name}: {len(part):,} rows, {part.sum()} frauds")