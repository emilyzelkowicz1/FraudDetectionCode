import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

#load and clean the data
def load_and_clean(path):
    df = pd.read_csv(path, nrows=1_048_575)
    assert df["isFraud"].sum() == 1142, "wrong file or row count"
    assert df.isna().sum().sum() == 0
    df = df.drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"])
    df = pd.get_dummies(df, columns=["type"], dtype=int)
    return df

def split(df):
    X, y = df.drop(columns="isFraud"), df["isFraud"]
    
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
    
    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    
    df = load_and_clean("data/raw/paysim.csv")
    parts = split(df)
    names = ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]
    
    for name, part in zip(names, parts):
        
        part.to_frame().to_parquet(f"data/processed/{name}.parquet") if name.startswith("y") \
            else part.to_parquet(f"data/processed/{name}.parquet")
    
    for name, y in zip(["train", "val", "test"], parts[3:]):
        print(name, len(y), y.sum())