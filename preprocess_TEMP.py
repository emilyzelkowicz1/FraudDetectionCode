#temporary
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

#testing with this but this is temp 
def resample(X, y, method):
    if method == "none":
        return X, ys
    if method == "smote":
        return SMOTE(random_state=42).fit_resample(X, y)                #1:1 fraud vs legit
    if method == "under":
        return RandomUnderSampler(random_state=42).fit_resample(X, y)   #1:1 fraud vs legit
    raise ValueError(method)
