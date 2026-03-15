"""Le date che mancano al GFS025."""

import os

import pandas as pd

cartella_GFS025 = '/media/daniele/Caradhras/GFS025_FraFerra'
range_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')

lista_date_mancati = []

for r in range_date:
    print(r)
    f_fmt = f'{r.year}{r.month:02d}{r.day:02d}'
    
    if len(os.listdir(f'{cartella_GFS025}/{f_fmt}')) < 17:
        lista_date_mancati.append(str(r))
        
perc = len(lista_date_mancati) / len(range_date) * 100

df = pd.DataFrame(index=lista_date_mancati)
df.to_csv('/home/daniele/ARPAL/Pioggia_AIxtreme/GFS025_mancanti.csv', index=True, header=False, mode='w')

print('\n\nDone')