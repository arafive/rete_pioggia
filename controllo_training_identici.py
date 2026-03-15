"""daniele.carnevale, data di creazione: Mon Mar 17 10:57:44 2025."""

import os

import numpy as np
import pandas as pd

df = pd.read_csv('/run/media/daniele.carnevale/Daniele2TB/test/rete_pioggia/df_risultati_training.csv', index_col=[0, 1])
df = df.iloc[0:38, :]

for c1 in df.columns:
    for c2 in df.columns:
    
        if c1 == c2:
            print('continuo')
            continue
        else:
            cond = (df[c1] == df[c2]).values.all()
            print(cond)
            if cond:
                print(f'{c1} = {c2}')
    
    
print('\n\nDone')