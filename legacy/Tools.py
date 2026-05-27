from sklearn.preprocessing import OneHotEncoder,LabelEncoder
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn import datasets
def load_dataset(name='name',normalize_type='standard'):
    X,y=datasets.fetch_openml(name,return_X_y=True)
    X=transferDiscreteValues(X)
    
    print(X.shape,np.unique(y))
    if normalize_type=='standard':
        X=StandardScaler().fit_transform(X)
    elif normalize_type=='minmax':
        X=MinMaxScaler().fit_transform(X)
    elif normalize_type=='none':
        pass
    else:
        raise ValueError(f"Invalid normalize_type: {normalize_type}")
    y=LabelEncoder().fit_transform(y)
    print(np.unique(y))
    return X,y
    
def transferDiscreteValues(df):
    new_df=df.copy()
    class_le = OneHotEncoder()
    X1=OneHotEncoder().fit_transform(df[df.dtypes[df.dtypes=='category'].index]).todense()
    X2=df[df.dtypes[df.dtypes!='category'].index].values
    #X2=MinMaxScaler().fit_transform(df[df.dtypes[df.dtypes!='category'].index].values)
    X=np.array(np.concatenate((X1,X2),axis=1))
    return X


import numpy as np

def cluster_accuracy(y_pred, y_true):
    """
    ACC-match (Fränti & Sieranoja, Applied Computing and Intelligence):
    symmetric clustering accuracy defined as the minimum of two greedy matches.

    Args:
        y_pred (array-like): predicted cluster labels
        y_true (array-like): ground-truth labels

    Returns:
        float: clustering accuracy in [0,1]
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)

    # basic checks
    if y_pred.size == 0 or y_true.size == 0 or y_pred.size != y_true.size:
        return 0.0

    # remap labels to compact 0..K-1
    _, pred = np.unique(y_pred, return_inverse=True)
    _, true = np.unique(y_true, return_inverse=True)

    # build contingency table
    Kp = pred.max() + 1
    Kt = true.max() + 1
    w = np.zeros((Kp, Kt), dtype=np.int64)
    np.add.at(w, (pred, true), 1)

    n = w.sum()
    if n == 0:
        return 0.0

    # one-way greedy matches
    acc_pred_to_true = w.max(axis=1).sum() / n
    acc_true_to_pred = w.max(axis=0).sum() / n

    # symmetric ACC-match
    return float(min(acc_pred_to_true, acc_true_to_pred))
