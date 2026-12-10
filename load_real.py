import sys
import pandas as pd
import pandas.core.indexes.base
import pandas.core.indexes.range

sys.modules["pandas.indexes"] = pd.core.indexes
sys.modules["pandas.indexes.base"] = pd.core.indexes.base
sys.modules["pandas.indexes.range"] = pd.core.indexes.range

from pandas.compat.pickle_compat import Unpickler

with open("data/LSWMD.pkl", "rb") as f:
    df = Unpickler(f, encoding="latin1").load()
print(df.shape)
print(df.columns)
print(df["failureType"].head())