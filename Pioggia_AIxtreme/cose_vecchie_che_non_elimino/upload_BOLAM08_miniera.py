'''
Descrizione:

'''

import os
import sys
import time
import random

import pandas as pd

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')

cartella_input = '/media/daniele/Caradhras/BOLAM'
cartella_output = '/project/meteo/DanieleC/BOLAM'
indirizzo = 'dcarnevale@linuxge.ge.infn.it'
shuffola_date = False 

if os.path.exists(cartella_input):
    pass
else:
    cartella_input = '/mnt/ARC_STORICO'

range_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')

if shuffola_date:
    random.seed(id_script)
    range_date = [str(x) for x in range_date]
    random.shuffle(range_date)
    range_date = pd.to_datetime(range_date)

sys.path.append(cartella_input)

for i in range_date:
    
    i_fmt = f'{i.year}/{i.month:02d}/{i.day:02d}'
    c_in = f'{cartella_input}/{i_fmt}'
    c_out = f'{cartella_output}/{i_fmt}/.'

    os.system(f"rsync -ahvvP --size-only {c_in}/bo08_{i.year}{i.month:02d}{i.day:02d}00.grib2 {indirizzo}:{c_out}")

print('\n\nDone')
