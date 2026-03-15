"""Estrazione dati con CDO+wgrib (1/2)."""

import os
import sys
import time
import random
import logging
import colorlog
import subprocess

import numpy as np
import pandas as pd

from datetime import timedelta

# TODO parallelizza il codice

from joblib import delayed
from joblib import Parallel

log_colors = {
    'DEBUG': 'white', # blue, light_blue
    'INFO': 'green', # light_green
    'WARNING': 'yellow', # light_yellow
    'ERROR': 'red', # light_red
    'CRITICAL': 'purple', # light_purple
}

formatter = colorlog.ColoredFormatter('\n%(log_color)s[%(levelname)s] %(asctime)s - %(message)s',
                                      log_colors=log_colors,
                                      datefmt='%Y-%m-%d %H:%M:%S')

handler = logging.StreamHandler()
logger = colorlog.getLogger('bot_logger')
handler.setFormatter(formatter)
logger.setLevel(logging.DEBUG)
logger.addHandler(handler)

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')

def printa_tempo_elapsed(t_inizio, t_fine, nota=None):
    elapsed_tempo = timedelta(seconds=t_fine - t_inizio)
    if nota:
        print(f'\n>>> {nota}: {elapsed_tempo.days:01} day, {elapsed_tempo.seconds//3600:02}:{elapsed_tempo.seconds//60%60:02}:{elapsed_tempo.seconds%60:02}')
    else:
        print(f'\n>>> {elapsed_tempo.days:01} day, {elapsed_tempo.seconds//3600:02}:{elapsed_tempo.seconds//60%60:02}:{elapsed_tempo.seconds%60:02}')

# %%

cartella_lavoro = '/home/daniele/ARPAL/Pioggia_AIxtreme'
# cartella_HD     = '/mnt/ARC_STORICO/BOLAM'
cartella_HD     = '/media/daniele/Caradhras/MOLOCH'
cartella_output = '/media/daniele/Caradhras/Estrazioni_AIxtreme'
regione         = 'Liguria'
modello         = 'MOLOCH'
shuffola_date   = False
jobs            = 4

# lista_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')
lista_date = pd.date_range('2020-01-07', '2020-01-20', freq='1D')

if shuffola_date:
    random.seed(id_script)
    lista_date = [str(x) for x in lista_date]
    random.shuffle(lista_date)
    lista_date = pd.to_datetime(lista_date)

# Vedi i .ctl per i dettagli
dizionario_nomi_parametri = {
    '8.1.0': 'param8.1.0', # kg/m^2
    '2.2.0': '10u', # m/s
    '3.2.0': '10v', # m/s
}

cartella_csv_stazioni = cartella_lavoro
nome_file_coordinate = f'df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{modello}.csv'
# !!! Il nome 'coordinte_uniche' ora è fuorviante. Mi sono deciso ad estrarle tutte direttamente, anche i doppioni per sicurezza
df_coordinate_uniche = pd.read_csv(f'{cartella_csv_stazioni}/{nome_file_coordinate}', index_col=0)
df_punti_modello = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{modello}.csv', index_col=0)
df_coordinate = df_punti_modello.loc[df_coordinate_uniche.index]

### Controllo approfondito delle date già fatte da passare al primo ciclo for
if os.path.exists(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv'):
    print('Esiste il file odierno delle date da processare.')
    lista_date = pd.read_csv(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv', index_col=0, parse_dates=True).index
else:
    str_lista_date = [str(x) for x in lista_date]
    for data in lista_date:
        fmt_data = f"{data.year}_{data.month:02d}_{data.day:02d}_00-00-00"
    
        for stazione in df_coordinate.index:
            # print(stazione, data)
    
            for var in dizionario_nomi_parametri.values():
                # print(stazione, data, var)
                lista_condizioni = []
                if os.path.exists(f'{cartella_output}/{regione}/{modello}/{stazione}/{var}/{fmt_data}.csv'):
                    lista_condizioni.append(True)
                else:
                    lista_condizioni.append(False)
    
        if all(lista_condizioni):
            # print(f'La data {data} è stata totalmente estratta.')
            str_lista_date.remove(str(data))
        else:
            print(f'*** La data {data} va ancora finita di processare.')
    
    
    lista_date = [pd.to_datetime(x) for x in str_lista_date]
    pd.DataFrame(index=lista_date).to_csv(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv')

# %%

def estrazione_MOLOCH(data):
    """
    

    Parameters
    ----------
    data : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    """
    t_inizio = time.time()

    cartella_file_grib = f"{cartella_HD}/{data.strftime(format='%Y/%m/%d')}"
    nome_file_grib = f"molita15_{data.strftime(format='%Y%m%d')}00.grib2"
    nome_file_output = f"{data.strftime(format='%Y_%m_%d_%H-%M-%S')}"
    
    cartella_output_modello = f'{cartella_output}/{regione}/{modello}'
    os.makedirs(cartella_output_modello, exist_ok=True)
    
    for stazione in df_coordinate.index:

        cartella_output_stazione = f'{cartella_output_modello}/{stazione}'
        os.makedirs(cartella_output_stazione, exist_ok=True)

        ### Punto più vicino (A)
        lat_punto_A = df_coordinate.loc[stazione, 'lat_A']
        lon_punto_A = df_coordinate.loc[stazione, 'lon_A']

        ### Secondo più vicino (B)
        lat_punto_B = df_coordinate.loc[stazione, 'lat_B']
        lon_punto_B = df_coordinate.loc[stazione, 'lon_B']

        ### Terzo più vicino (C)
        lat_punto_C = df_coordinate.loc[stazione, 'lat_C']
        lon_punto_C = df_coordinate.loc[stazione, 'lon_C']

        ### Quarto più vicino (D)
        lat_punto_D = df_coordinate.loc[stazione, 'lat_D']
        lon_punto_D = df_coordinate.loc[stazione, 'lon_D']
        
        ### Estrazione
        cartella_tmp = f'{cartella_output_modello}/tmp'
        os.makedirs(cartella_tmp, exist_ok=True)

        for nome_parametro in dizionario_nomi_parametri:
            nome_variabile_corto = dizionario_nomi_parametri[nome_parametro]
            
            if nome_variabile_corto == 'param8.1.0':
                cartella_output_variabile = f'{cartella_output_stazione}/tp3'
            else:
                cartella_output_variabile = f'{cartella_output_stazione}/{nome_variabile_corto}'
            
            os.makedirs(cartella_output_variabile, exist_ok=True)
            
            ### Serie di condizioni
            check_nome = int(subprocess.check_output(f"if cdo showname {cartella_file_grib}/{nome_file_grib} | grep -q '{nome_variabile_corto}'; then echo -n 1; else echo -n 0; fi", shell=True, text=True))
            check_param = int(subprocess.check_output(f"if cdo showparam {cartella_file_grib}/{nome_file_grib} | grep -q '{nome_parametro}'; then echo -n 1; else echo -n 0; fi", shell=True, text=True))

            if not all([check_nome, check_param]):
                logger.warning(f'Il nome {nome_variabile_corto} e/o il parametro {nome_parametro} non sono presenti nel file {nome_file_grib}. Continuo.')
                continue
            
            if os.path.exists(f'{cartella_output_variabile}/{nome_file_output}.csv'):
                logger.info(f'Il file {cartella_output_variabile}/{nome_file_output}.csv esiste già. Continuo.')
                continue

            if not os.path.exists(f'{cartella_file_grib}/{nome_file_grib}'):
                logger.warning(f'Il file {cartella_file_grib}/{nome_file_grib} non esiste. Continuo.')
                continue
            ###

            print(f'{modello} - {data} [{list(lista_date).index(data)+1}/{len(lista_date)}] - {stazione} [{list(df_coordinate.index).index(stazione)+1}/{len(df_coordinate)}] - {nome_variabile_corto} [{list(dizionario_nomi_parametri.values()).index(nome_variabile_corto)+1}/{len(list(dizionario_nomi_parametri.values()))}]')

            df_variabile = pd.DataFrame()
                    
            for lat, lon, lettera in zip([lat_punto_A, lat_punto_B, lat_punto_C, lat_punto_D], [lon_punto_A, lon_punto_B, lon_punto_C, lon_punto_D], ['A', 'B', 'C', 'D']):
                os.system(f'cdo outputtab,param,name,date,time,value -selparam,{nome_parametro} -remapnn,lon={lon}/lat={lat} {cartella_file_grib}/{nome_file_grib} > {cartella_tmp}/{nome_file_output}_{lettera}.csv')
                os.system(f"sed -i 's/ \+/,/g' {cartella_tmp}/{nome_file_output}_{lettera}.csv")
                os.system(f"sed -i 's/#//g' {cartella_tmp}/{nome_file_output}_{lettera}.csv")
                df = pd.read_csv(f'{cartella_tmp}/{nome_file_output}_{lettera}.csv', skiprows=[1])
                df.index = [pd.to_datetime(f'{x} {y}') for x, y in zip(df['date'], df['time'])]
                
                if nome_parametro == '2.2.0' and nome_parametro == '10u':
                    df = df[df['name'] == nome_parametro]
                    
                elif nome_parametro == '3.2.0' and nome_parametro == '10v':
                    df = df[df['name'] == nome_parametro]
                        
                df = df['value']
                df = df.rename(f'{nome_variabile_corto}_{lettera}')
                df.to_csv(f'{cartella_tmp}/{nome_file_output}_{lettera}.csv', index=True, header=True, mode='w', na_rep=np.nan)
            
            a = pd.read_csv(f'{cartella_tmp}/{nome_file_output}_A.csv', index_col=0, parse_dates=True)
            b = pd.read_csv(f'{cartella_tmp}/{nome_file_output}_B.csv', index_col=0, parse_dates=True)
            c = pd.read_csv(f'{cartella_tmp}/{nome_file_output}_C.csv', index_col=0, parse_dates=True)
            d = pd.read_csv(f'{cartella_tmp}/{nome_file_output}_D.csv', index_col=0, parse_dates=True)
        
            df_variabile = pd.concat([df_variabile, a, b, c, d], axis=1)
            os.system(f'rm {cartella_tmp}/{nome_file_output}_A.csv {cartella_tmp}/{nome_file_output}_B.csv {cartella_tmp}/{nome_file_output}_C.csv {cartella_tmp}/{nome_file_output}_D.csv')

            if df_variabile.isnull().values.any():
                logger.error(f'L\'estrazione della variabile {nome_variabile_corto} [param {nome_parametro}] del file {cartella_file_grib}/{nome_file_grib} ha restituito dei NaN. Esco.')
                sys.exit(0)
            
            try:
                df_variabile.to_csv(f'{cartella_output_variabile}/{nome_file_output}.csv', mode='w', header=True, index=True, na_rep=np.nan)
            except FileExistsError:
                continue

    printa_tempo_elapsed(t_inizio, time.time(), nota=f'Tempo impiegato per {data} [{list(lista_date).index(data)+1}/{len(lista_date)}]')


Parallel(n_jobs=jobs, verbose=1000)(delayed(estrazione_MOLOCH)(data) for data in lista_date)

os.system(f'rm -rf {cartella_output}/{regione}/{modello}/tmp')

print('\n\nDone')
