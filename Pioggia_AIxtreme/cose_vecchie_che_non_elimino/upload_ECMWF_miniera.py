
import os
import sys

import pandas as pd

cartella_input = '/mnt/ARC_STORICO/ECMWF'
cartella_output = '/project/meteo/DanieleC/ECMWF'
indirizzo = 'dcarnevale@linuxge.ge.infn.it'
range_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')

sys.path.append(cartella_input)

for i in range_date:
    
    i_fmt = f'{i.year}/{i.month:02d}/{i.day:02d}'
    c_in = f'{cartella_input}/{i_fmt}'
    c_out = f'{cartella_output}/{i_fmt}/.'

    os.system(f"rsync -arzhvPu --size-only --info=progress2 {c_in}/ecmf_0.1_{i.year}{i.month:02d}{i.day:02d}00_181x161_2_20_34_50_undef_undef.grb {indirizzo}:{c_out}")

print('\n\nDone')
