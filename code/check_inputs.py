"""Check alignment before fitting. No individual records are printed."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--larger', action='store_true')
args = parser.parse_args()
base = Path(__file__).resolve().parents[1] / 'inputs'

def read(name):
    frame = pd.read_csv(base / name).set_index('number', verify_integrity=True)
    if len(frame) != 3033 or frame.index.hasnans or frame.isna().any().any():
        raise ValueError(f'{name}: expected 3,033 complete, uniquely keyed rows')
    return frame

d = read('analysis.csv')
if d.information_type.value_counts().to_dict() != {1:1069, 0:1964}:
    raise ValueError('Unexpected information type counts')
for name in ['extra_counts.csv','rttr_analysis_input.csv'] + (['larger_lexical.csv'] if args.larger else []):
    other = read(name).loc[d.index]
    for col in other.columns.intersection(d.columns):
        if name == 'larger_lexical.csv' and col in ('lexical_density','z_lexical_density'):
            continue
        if not pd.api.types.is_numeric_dtype(other[col]):
            if not other[col].equals(d[col]):
                raise ValueError(name+": inconsistent "+col)
            continue
        np.testing.assert_allclose(other[col], d[col], atol=1e-10, rtol=1e-10, err_msg=name+': '+col)
    if name == 'extra_counts.csv':
        np.testing.assert_allclose(d.log_followers, np.log1p(other['followers count']))
    if name == 'larger_lexical.csv':
        x = other.lexical_density
        np.testing.assert_allclose(other.z_lexical_density, (x-x.mean())/x.std(), atol=1e-10)
for col in d.filter(regex='^z_'):
    x = d[col[2:]]
    np.testing.assert_allclose(d[col], (x-x.mean())/x.std(), atol=1e-10)
print('Input membership, consistency and sample standardization checked.')
