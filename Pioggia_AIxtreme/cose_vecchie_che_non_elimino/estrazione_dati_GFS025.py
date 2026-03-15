'''
Descrizione:
    
    estrazione dei punti stazione sulla Liguria dal modello GFS (0.25°)

    per prendere il GFS a 0.25° dalla NAS ho fatto: rsync -ahvvP --size-only --exclude '*-*' /media/daniele/Caradhras/GFS025_FraFerra/ wavewatch@enerclim01.dicca.unige.it:/vhe/nasmetocean/wavewatch/wrf/gfs/2020*

    I file sono del tipo GRIBFILE.AAA
    
    va lanciato con: bash run_background_sh.sh estrazione_dati_GFS025.sh

'''

import os
import copy
import time
import random
import warnings

import numpy as np
import xarray as xr
import pandas as pd

import matplotlib.pyplot as plt

from datetime import timedelta

plt.rc('font', family='Helvetica', weight='normal', size=8)

warnings.filterwarnings('ignore')

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')


def f_variabile_livello_singolo_GFS025(indice_tempo, nome_variabile_pynio, lat_A, lat_B, lat_C, lat_D, lon_A, lon_B, lon_C, lon_D):

    # nome_indice_temporale = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'time' in s][0]]
    # indice_tempo = [data + pd.DateOffset(seconds=x) for x in (ds[nome_indice_temporale] / np.timedelta64(1, 's')).values]

    punto_A = ds[nome_variabile_pynio].sel(lat_0=lat_A, lon_0=lon_A)
    punto_B = ds[nome_variabile_pynio].sel(lat_0=lat_B, lon_0=lon_B)
    punto_C = ds[nome_variabile_pynio].sel(lat_0=lat_C, lon_0=lon_C)
    punto_D = ds[nome_variabile_pynio].sel(lat_0=lat_D, lon_0=lon_D)

    df = pd.DataFrame(
        {
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_A": punto_A.values,
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_B": punto_B.values,
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_C": punto_C.values,
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_D": punto_D.values,
        }, index=indice_tempo)

    return df


def f_variabile_livello_pressione_GFS025(indice_tempo, nome_variabile_pynio, lat_A, lat_B, lat_C, lat_D, lon_A, lon_B, lon_C, lon_D):

    # nome_indice_temporale = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'time' in s][0]]
    # indice_tempo = [data + pd.DateOffset(seconds=x) for x in (ds[nome_indice_temporale] / np.timedelta64(1, 's')).values]

    df = pd.DataFrame(index=indice_tempo)

    nome_indice_verticale = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if s.startswith('lv_')][0]]

    if 'HTGL' in nome_indice_verticale:
        iteratore_verticale = ds[nome_indice_verticale].values
    else: # lv_ISBL0
        iteratore_verticale = ds[nome_indice_verticale].values[::-1]

    for p in iteratore_verticale:
        if p in [1000., 2000., 3000., 5000., 7000., 10000., 15000., 20000., 25000.]:
            continue

        if nome_indice_verticale == 'lv_HTGL1':
            punto_A = ds[nome_variabile_pynio].sel(lat_0=lat_A, lon_0=lon_A, lv_HTGL1=p)
            punto_B = ds[nome_variabile_pynio].sel(lat_0=lat_B, lon_0=lon_B, lv_HTGL1=p)
            punto_C = ds[nome_variabile_pynio].sel(lat_0=lat_C, lon_0=lon_C, lv_HTGL1=p)
            punto_D = ds[nome_variabile_pynio].sel(lat_0=lat_D, lon_0=lon_D, lv_HTGL1=p)
            p = f'{int(p)}m'

        elif nome_indice_verticale == 'lv_HTGL2':
            punto_A = ds[nome_variabile_pynio].sel(lat_0=lat_A, lon_0=lon_A, lv_HTGL2=p)
            punto_B = ds[nome_variabile_pynio].sel(lat_0=lat_B, lon_0=lon_B, lv_HTGL2=p)
            punto_C = ds[nome_variabile_pynio].sel(lat_0=lat_C, lon_0=lon_C, lv_HTGL2=p)
            punto_D = ds[nome_variabile_pynio].sel(lat_0=lat_D, lon_0=lon_D, lv_HTGL2=p)
            p = f'{int(p)}m'

        elif nome_indice_verticale == 'lv_ISBL0':
            punto_A = ds[nome_variabile_pynio].sel(lat_0=lat_A, lon_0=lon_A, lv_ISBL0=p)
            punto_B = ds[nome_variabile_pynio].sel(lat_0=lat_B, lon_0=lon_B, lv_ISBL0=p)
            punto_C = ds[nome_variabile_pynio].sel(lat_0=lat_C, lon_0=lon_C, lv_ISBL0=p)
            punto_D = ds[nome_variabile_pynio].sel(lat_0=lat_D, lon_0=lon_D, lv_ISBL0=p)
            p = int(p / 100)

        else:
            err = f'{nome_indice_verticale} che ho trovato non è tra le possibilità.'
            raise Exception(err)

        df_p = pd.DataFrame(
            {
                f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_A": punto_A.values,
                f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_B": punto_B.values,
                f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_C": punto_C.values,
                f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_D": punto_D.values,
            }, index=indice_tempo)

        df = pd.concat([df, df_p], axis=1)

    return df


def printa_tempo_elapsed(t_inizio, t_fine, nota=None):
    elapsed_tempo = timedelta(seconds=t_fine - t_inizio)
    if nota:
        print(f'\n>>> {nota}: {elapsed_tempo.days:01} day, {elapsed_tempo.seconds//3600:02}:{elapsed_tempo.seconds//60%60:02}:{elapsed_tempo.seconds%60:02}')
    else:
        print(f'\n>>> {elapsed_tempo.days:01} day, {elapsed_tempo.seconds//3600:02}:{elapsed_tempo.seconds//60%60:02}:{elapsed_tempo.seconds%60:02}')


# %%

cartella_lavoro = '/home/daniele/ARPAL/Pioggia_AIxtreme'
cartella_HD     = '/media/daniele/Caradhras/GFS025_FraFerra'
cartella_output = '/media/daniele/Caradhras/Estrazioni_AIxtreme'
regione         = 'Liguria'
modello         = 'GFS025'
shuffola_date   = False

# lista_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')
lista_date = pd.date_range('2023-09-01', '2023-12-31', freq='1D')

if shuffola_date:
    random.seed(id_script)
    lista_date = [str(x) for x in lista_date]
    random.shuffle(lista_date)
    lista_date = pd.to_datetime(lista_date)

'''
Prima di cominciare cambio le estensioni dei file di Fra in "grib", così pynio non mi da quel warning noiosissimo

# for data in lista_date:
#     cartella_file_grib = f'{cartella_HD}/{data.year}{data.month:02d}{data.day:02d}'
    
#     lista_file_grib = sorted([x for x in os.listdir(cartella_file_grib) if x.startswith('GRIBFILE') and not x.endswith('.grib')])[0:17] # Sono le prime 48 ore da 0 a +48 a passo di 3h, file da AAA a AAQ
    
#     if len(lista_file_grib) == 0:
#         print(f'Non c\'è nessun file da modificare in {cartella_file_grib}.')
#     elif len([x for x in os.listdir(cartella_file_grib) if x.startswith('GRIBFILE') and x.endswith('.grib')]) == 17:
#         print(f'Tutti i file nella {cartella_file_grib} sono già stati modificati.')
#     else:
#         for l in lista_file_grib:
#             nuovo_nome = f"GRIBFILE{l.split('.')[1]}.grib"
#             os.system(f'mv {cartella_file_grib}/{l} {cartella_file_grib}/{nuovo_nome}')
'''

dizionario_nomi_variabili = {
    'TMP_P0_L1_GLL0': 'ts',
    'TMP_P0_L100_GLL0': 't', # profilo verticale
    'TMP_P0_L103_GLL0': 'tm', # dal suolo
    'RH_P0_L100_GLL0': 'r', # profilo verticale
    'RH_P0_L103_GLL0': 'r2',
    'UGRD_P0_L100_GLL0': 'u', # profilo verticale
    'UGRD_P0_L103_GLL0': 'um', # dal suolo
    'VGRD_P0_L100_GLL0': 'v', # profilo verticale
    'VGRD_P0_L103_GLL0': 'vm', # dal suolo
    # 'PRES_P0_L1_GLL0': '', # ???
    # 'PRES_P0_L103_GLL0': '', # ??? a 80 metri
    'PRMSL_P0_L101_GLL0': 'mslp',
    'HGT_P0_L100_GLL0': 'gh', # profilo verticale
    # 'APCP_P8_L1_GLL0_acc': 'tp3', # è una cumulata a 3 in questo caso (se mi limito a +48) ## !!! ha problemi a leggere queste variabili, non le estraggo o le estraggo dopo
    # 'ACPCP_P8_L1_GLL0_acc': 'cp3', # è una cumulata a 3 in questo caso (se mi limito a +48) ## !!! ha problemi a leggere queste variabili, non le estraggo o le estraggo dopo
    # 'DSWRF_P8_L1_GLL0_avg': 'dswrf',
    # 'USWRF_P8_L1_GLL0_avg': 'uswrf',
    # 'DLWRF_P8_L1_GLL0_avg': 'dlwrf',
    # 'ULWRF_P8_L1_GLL0_avg': 'ulwrf',
}

# cartella_csv_stazioni = f'/home/daniele/ARPAL/Dati_progetto_ARPAL_Mazzino/{regione}/Dati_postprocessati'
# df_coordinate = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_{regione}.csv', index_col=0)

cartella_csv_stazioni = cartella_lavoro
# nome_file_coordinate = f'df_coordinate_stazioni_da_estrarre_regione_{regione}.csv' 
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
        # fmt_data = f"{data.split('-')[0]}_{data.split('-')[1]}_{data.split('-')[2].split()[0]}_00-00-00"
        fmt_data = f"{data.year}_{data.month:02d}_{data.day:02d}_00-00-00"
    
        for stazione in df_coordinate.index:
            # print(stazione, data)
    
            for var in dizionario_nomi_variabili.values():
                # print(stazione, data, var)
                lista_condizioni = []
                if os.path.exists(f'{cartella_output}/{regione}/{modello}/{stazione}/{var}/{fmt_data}.csv'):
                    lista_condizioni.append(True)
                else:
                    lista_condizioni.append(False)
    
        if all(lista_condizioni):
            print(f'La data {data} è stata totalmente estratta.')
            str_lista_date.remove(str(data))
        else:
            print(f'*** La data {data} va ancora finita di processare.')
    
    
    lista_date = [pd.to_datetime(x) for x in str_lista_date]
    pd.DataFrame(index=lista_date).to_csv(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv')

print(f'\n*** len(lista_date): {len(lista_date)} ***\n')

# %%

for data in lista_date:
    t_inizio = time.time()
    cartella_file_grib = f'{cartella_HD}/{data.year}{data.month:02d}{data.day:02d}'

    if not os.path.exists(cartella_file_grib):
        # print(f'La cartella {cartella_file_grib} non esiste. Continuo.')
        continue

    # lista_file_grib = sorted([x for x in os.listdir(cartella_file_grib) if x.startswith('GRIBFILE') and not x.endswith('.grib')])[0:17] # !!! Sono le prime 48 ore da 0 a +48 a passo di 3h, file da AAA a AAQ
    lista_file_grib = sorted([x for x in os.listdir(cartella_file_grib) if x.startswith('GRIBFILEA')])[0:17] # !!! Sono le prime 48 ore da 0 a +48 a passo di 3h, file da AAA a AAQ

    if len(lista_file_grib) != 17:
        print(f'I file grib nella cartella {cartella_file_grib} non sono tutti e 17. Continuo.')
        continue

    nome_file_output = f'{data.year}_{data.month:02d}_{data.day:02d}_{data.hour:02d}-{data.minute:02d}-{data.second:02d}'

    cartella_output_modello = f'{cartella_output}/{regione}/{modello}'
    os.makedirs(cartella_output_modello, exist_ok=True)

    for stazione in df_coordinate.index:

        cartella_output_stazione = f'{cartella_output_modello}/{stazione}'
        os.makedirs(cartella_output_stazione, exist_ok=True)

        for nome_variabile in dizionario_nomi_variabili:
            nome_variabile_corto = dizionario_nomi_variabili[nome_variabile]
            df_variabile = pd.DataFrame()

            cartella_output_variabile = f'{cartella_output_stazione}/{nome_variabile_corto}'
            os.makedirs(cartella_output_variabile, exist_ok=True)

            ### Check se il file estratto esiste già
            if os.path.exists(f'{cartella_output_variabile}/{nome_file_output}.csv'):
                # print(f'Il file {nome_file_output}.csv della variabile {nome_variabile_corto} esiste già in {cartella_output_stazione}. Continuo.')
                continue

            for file_grib in lista_file_grib:

                try:
                    t1 = time.time()
                    ds = xr.open_mfdataset(f'{cartella_file_grib}/{file_grib}', engine='pynio')
                    t2 = time.time()
                    # print(f'tempo di apertura: {t2-t1} secondi\n')
                except:
                    # print(f'\n\nProblemi con il file {cartella_file_grib}/{file_grib}. Continuo.\n\n')
                    continue

                initial_time = copy.copy(data)
                forecast_time = initial_time + pd.DateOffset(hours=int(ds.TMP_P0_L100_GLL0.attrs['forecast_time'][0]))

                # print(file_grib, data, forecast_time, f" +{pd.DateOffset(hours=int(ds.TMP_P0_L100_GLL0.attrs['forecast_time'][0]))}\n")

                ### Lo studio della griglia e la selezione dei punti da estrarre l'ho già fatta nello script "trovo_estrazioni_uniche.py"

                ### Dimensions
                # for i in ds.dims:
                #     print(f'\n--- Dimensione: {i}, Shape: {ds[i].shape}')
                #     print(f'\n    {ds[i].coords}')
                #     print(f'\n    Attributi: {ds[i].attrs}\n')

                # print('  #   #   #   #   #   #   #   #  ')
                # print('#   #   #   #   #   #   #   #   #')
                # print('  #   #   #   #   #   #   #   #  ')

                ### Variabili
                # for i in ds.variables:
                #     print(f'\n--- Variabile: {i}, Shape: {ds[i].shape}')
                #     print(f'\n      {ds[i].coords}')
                #     print(f'\n      {ds[i].attrs}')

                ### Check se la variabile è nel file
                if nome_variabile not in list(ds.variables):
                    # print(f'La variabile {nome_variabile} ({nome_variabile_corto}) non esiste nel file {file_grib}. Continuo.')
                    continue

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

                print(f'{modello} - file {file_grib} [{lista_file_grib.index(file_grib)+1}/{len(lista_file_grib)}] - {data} [{list(lista_date).index(data)+1}/{len(lista_date)}] - {stazione} [{list(df_coordinate.index).index(stazione)+1}/{len(df_coordinate)}] - {nome_variabile_corto} [{list(dizionario_nomi_variabili.values()).index(nome_variabile_corto)+1}/{len(list(dizionario_nomi_variabili.values()))}]')

                if nome_variabile not in ['TMP_P0_L100_GLL0', 'TMP_P0_L103_GLL0', 'RH_P0_L100_GLL0', 'UGRD_P0_L100_GLL0', 'UGRD_P0_L103_GLL0', 'VGRD_P0_L100_GLL0', 'VGRD_P0_L103_GLL0', 'HGT_P0_L100_GLL0']:
                    df_variabile_istante = f_variabile_livello_singolo_GFS025([forecast_time], nome_variabile, lat_punto_A, lat_punto_B, lat_punto_C, lat_punto_D, lon_punto_A, lon_punto_B, lon_punto_C, lon_punto_D)

                else:
                    df_variabile_istante = f_variabile_livello_pressione_GFS025([forecast_time], nome_variabile, lat_punto_A, lat_punto_B, lat_punto_C, lat_punto_D, lon_punto_A, lon_punto_B, lon_punto_C, lon_punto_D)

                df_variabile = pd.concat([df_variabile, df_variabile_istante], axis=0)

            # Arrotondo i valori per risparmiare spazio
            df_variabile = df_variabile.astype(float).round(2)

            # Prendo solo fino a +48 h
            df_variabile = df_variabile.loc[data:data + pd.DateOffset(hours=48)]

            try:
                df_variabile.to_csv(f'{cartella_output_variabile}/{nome_file_output}.csv', mode='w', header=True, index=True, na_rep=np.nan)
            except FileExistsError:
                continue

    printa_tempo_elapsed(t_inizio, time.time(), nota=f'Tempo impiegato per {data} [{list(lista_date).index(data)+1}/{len(lista_date)}]')

print('\n\nDone')
