import numpy as np

from mmm.data import (
    N_TRAIN,
    N_WEEKS,
    add_competitor_resid,
    add_features,
    load_raw,
    train_test_split_ts,
)


def test_split_is_contiguous_and_sized():
    df = add_features(load_raw())
    train, test = train_test_split_ts(df)
    assert len(train) == N_TRAIN and len(test) == N_WEEKS - N_TRAIN
    assert train["DATE"].max() < test["DATE"].min()


def test_competitor_resid_is_train_orthogonal_to_fourier():
    df = add_competitor_resid(add_features(load_raw()))
    tr = df.iloc[:N_TRAIN]
    assert abs(tr["competitor_resid"].mean()) < 1e-6 * tr["competitor_sales_B"].mean()
    for c in ["sin_1", "cos_1", "sin_2", "cos_2"]:
        assert abs(np.corrcoef(tr[c], tr["competitor_resid"])[0, 1]) < 1e-6