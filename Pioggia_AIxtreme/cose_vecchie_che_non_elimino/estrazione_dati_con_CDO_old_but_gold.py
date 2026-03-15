'''
Descrizione: Estrazione dei dati dai modelli con CDO

!!! cdo outputtab,name,param,date,time,lev,value -selname,param8.1.0 -remapnn,lon=8/lat=45 molita15_2024030700.grib2

vedi https://confluence.ecmwf.int/display/ECC/GRIB+tools
vedi https://www.cpc.ncep.noaa.gov/products/wesley/wgrib.html
vedi https://www.cpc.ncep.noaa.gov/products/wesley/wgrib2/
vedi https://ftp.cpc.ncep.noaa.gov/wd51we/wgrib/tricks.wgrib

'''

import os
import time
import warnings
import subprocess

import pandas as pd

warnings.filterwarnings('ignore')

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')


def estrazione(m, df_coord, pID):
    for stazione in df_coord.index:
        
        punti = ['A', 'B', 'C', 'D']
        for punto in punti:
            lat_punto = df_coord.loc[stazione, f'lat_{punto}']
            lon_punto = df_coord.loc[stazione, f'lon_{punto}']
            
            for param in pID:
                
                cartella_output_file = f'{cartella_output}/{stazione}/{param}'
                os.makedirs(cartella_output_file, exist_ok=True)
                nome_output_file = f'{data.year}_{data.month:02d}_{data.day:02d}_{data.hour:02d}-{data.minute:02d}-{data.second:02d}_{punto}.csv'
    
                if os.path.exists(f'{cartella_output_file}/{nome_output_file}') and not os.path.getsize(f'{cartella_output_file}/{nome_output_file}') == 0:
                    # print(f'{cartella_output_file}/{nome_output_file} esiste già. Continuo.')
                    continue
                
                print(f'{m} [{modelli.index(m)+1}/{len(modelli)}] · \
{stazione} [{list(df_coord.index).index(stazione)+1}/{len(df_coord)}] · \
{punto} [{punti.index(punto)+1}/{len(punti)}] · \
{param} [{pID.index(param)+1}/{len(pID)}]')
    
                # # # #   # # # #   # # # #
                # # # #   # # # #   # # # #    Comando CDO
                # # # #   # # # #   # # # #
                
                if m == 'ECMWF':
                    comando_cdo = f'cdo outputtab,name,param,date,time,lev,value -selcode,{param} -remapnn,lon={lon_punto}/lat={lat_punto}'

                elif m == 'BOLAM08' or m == 'GFS025':
                    comando_cdo = f'cdo outputtab,name,param,date,time,lev,value -selname,{param} -remapnn,lon={lon_punto}/lat={lat_punto}'
                
                os.system(f'{comando_cdo} {cartella_file_grib}/{nome_file_grib} > {cartella_output_file}/{nome_output_file}')
                os.system(f"sed -i ''/remapnn/d'' {cartella_output_file}/{nome_output_file}") # sovrascrive il file
                os.system(f"sed -i 's/ \+/,/g' {cartella_output_file}/{nome_output_file}")
                os.system(f"sed -i 's/#//g' {cartella_output_file}/{nome_output_file}")
                
# %%

regione       = 'Liguria'
modelli       = ['ECMWF', 'BOLAM08', 'GFS025']
cartelle_grib = ['/media/daniele/Moria', '/media/daniele/Caradhras', '/media/daniele/Caradhras/GFS025_FraFerra']
cartella_coordinate = '/home/daniele/ARPAL/Pioggia_AIxtreme'
lista_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')

###
### Tutto sto casino funziona perfettamente per BOLAM08
### Non capisco che problemi abbia con ECMWF
### Il GFS025 è seccantissimo perché non ho un unico file
###

for modello in ['BOLAM08']:
    cartella_grib = cartelle_grib[modelli.index(modello)]
    df_coordinate = pd.read_csv(f'{cartella_coordinate}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{modello}.csv', index_col=0)
    cartella_output = f'/media/daniele/Caradhras/Estrazioni_AIxtreme/{regione}/{modello}_CDO'
    os.makedirs(cartella_output, exist_ok=True)
    
    for data in lista_date:
        if modello == 'ECMWF':
            cartella_file_grib = f'{cartella_grib}/ECMWF/{data.year}/{data.month:02d}/{data.day:02d}'
            nome_file_grib = f'ecmf_0.1_{data.year}{data.month:02d}{data.day:02d}00_181x161_2_20_34_50_undef_undef.grb'
        
        elif modello == 'BOLAM08':
            cartella_file_grib = f'{cartella_grib}/BOLAM/{data.year}/{data.month:02d}/{data.day:02d}'
            nome_file_grib = f'bo08_{data.year}{data.month:02d}{data.day:02d}00.grib2'
        
        elif modello == 'GFS025':
            cartella_file_grib = f'{cartella_grib}/{data.year}{data.month:02d}{data.day:02d}'
            lista_file_grib = sorted([x for x in os.listdir(cartella_file_grib) if x.startswith('GRIBFILEA')])[0:17]
            # Devo fare il merging per trattare un solo file
            if not lista_file_grib:
                continue
            # subprocess.run([f'cat {cartella_file_grib}/*.grib > {cartella_file_grib}/merge_GFS025.grib'], shell=True)
            # nome_file_grib = 'merge_GFS025.grib'

        else:
            err = 'Il modello non è in lista'
            raise Exception(err)
            
        # # # #   # # # #   # # # #
        # # # #   # # # #   # # # #    Prendo i parametri identificativi
        # # # #   # # # #   # # # #

        if modello == 'ECMWF':
            try:
                comando_cdo = f'cdo showcode {cartella_file_grib}/{nome_file_grib}'
                param_ID = [int(x) for x in subprocess.check_output(comando_cdo, shell=True, text=True).split()]
                estrazione(modello, df_coordinate, param_ID)
            except subprocess.CalledProcessError:
                print(f'subprocess.CalledProcessError per il file {cartella_file_grib}/{nome_file_grib}. Continuo.')
                continue
            
        elif modello == 'BOLAM08':
            comando_cdo = f'cdo showname {cartella_file_grib}/{nome_file_grib}'
            param_ID = subprocess.check_output(comando_cdo, shell=True, text=True).split()
            estrazione(modello, df_coordinate, param_ID)
        
        elif modello == 'GFS025':
            # !!! Con il GFS faccio una cosa specifica perché i file sono divisi
            for nome_file_grib in lista_file_grib:
                comando_cdo = f'cdo showname {cartella_file_grib}/{nome_file_grib}'
                # Ogni file contine solo un tempo... Devo continuare da qui
                # tempo_cdo = 
                param_ID = subprocess.check_output(comando_cdo, shell=True, text=True).split()
                ssss
                estrazione(modello, df_coordinate, param_ID)

print('\n\nDone')
