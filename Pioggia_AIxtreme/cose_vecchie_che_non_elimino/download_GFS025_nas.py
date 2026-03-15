"""Download GFS025 dalla NAS Meteocean."""

import os
import string

import pandas as pd

cartella_lavoro = '/home/daniele/ARPAL/Pioggia_AIxtreme'
da_dove_scarico = 'wavewatch@enerclim01.dicca.unige.it:/vhe/nasmetocean/wavewatch/wrf/gfs'
verso_dove_scarico = '/media/daniele/Caradhras/GFS025_FraFerra'
lettere = string.ascii_uppercase[:17]

# %%

GFS025_mancante = pd.read_csv(f'{cartella_lavoro}/GFS025_mancanti.csv', index_col=0, parse_dates=True, header=None).index.tolist()
GFS025_mancante = [x.strftime(format='%Y%m%d') for x in GFS025_mancante]

# for data in GFS025_mancante:
#     os.makedirs(f'{verso_dove_scarico}/{data}', exist_ok=True)
    
#     for lettera in lettere:
#         comando = f'rsync -ahvvuP --stats {da_dove_scarico}/{data}/GRIBFILE.AA{lettera} {verso_dove_scarico}/{data}'
#         os.system(comando)

# TODO Rinomina i file che si chiamano ancora GRIBFILE.AAA in GRIBFILEAAA.grib

range_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')[::-1]

for i in range_date:
    nome_cartella = i.strftime(format='%Y%m%d')
    lista_file_cartella = os.listdir(f'{verso_dove_scarico}/{nome_cartella}')
    
    if not lista_file_cartella:
        continue
    
    else:
        condizioni = [x.endswith('.grib') for x in lista_file_cartella]
        
        if all(condizioni):
            continue
        
        else:
            for j in lista_file_cartella:
                nome_nuovo = f"{''.join(j.split('.'))}.grib"
                os.system(f'mv {verso_dove_scarico}/{nome_cartella}/{j} {verso_dove_scarico}/{nome_cartella}/{nome_nuovo}')

print('\n\nDone')

