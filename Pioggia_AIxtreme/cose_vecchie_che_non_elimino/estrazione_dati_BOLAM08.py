'''
Descrizione:
    
    estrazione dei punti stazione sulla Liguria dal modello BOLAM a 8.3 km (0.075°)

    Il grib generico è:
        bo08_YYYYMMDD00.grib2

'''

import os
import time
import random

import numpy as np
import xarray as xr
import pandas as pd

import matplotlib.pyplot as plt

from datetime import timedelta

plt.rc('font', family='Helvetica', weight='normal', size=8)

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')


def f_variabile_livello_singolo_BOLAM08(nome_variabile_pynio, indici_A, indici_B, indici_C, indici_D):

    nome_indice_temporale = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'time' in s][0]]
    indice_tempo = [data + pd.DateOffset(seconds=x) for x in (ds[nome_indice_temporale] / np.timedelta64(1, 's')).values]

    punto_A = ds[nome_variabile_pynio].isel(xgrid_0=indici_A[0], ygrid_0=indici_A[1])
    punto_B = ds[nome_variabile_pynio].isel(xgrid_0=indici_B[0], ygrid_0=indici_B[1])
    punto_C = ds[nome_variabile_pynio].isel(xgrid_0=indici_C[0], ygrid_0=indici_C[1])
    punto_D = ds[nome_variabile_pynio].isel(xgrid_0=indici_D[0], ygrid_0=indici_D[1])

    df = pd.DataFrame(
        {
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_A": np.squeeze(punto_A.values),
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_B": np.squeeze(punto_B.values),
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_C": np.squeeze(punto_C.values),
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_D": np.squeeze(punto_D.values),
        }, index=indice_tempo)

    return df


def f_variabile_livello_pressione_BOLAM08(nome_variabile_pynio, indici_A, indici_B, indici_C, indici_D):

    nome_indice_temporale = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'time' in s][0]]
    indice_tempo = [data + pd.DateOffset(seconds=x) for x in (ds[nome_indice_temporale] / np.timedelta64(1, 's')).values]

    df = pd.DataFrame(index=indice_tempo)

    nome_indice_pressione = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'ISBL' in s][0]]

    for p in ds[nome_indice_pressione].values[::-1]:

        if p in np.arange(0, 300, 1): # i livelli così in alto non li estraggo
            continue

        if nome_indice_pressione == 'lv_ISBL0':
            punto_A = ds[nome_variabile_pynio].isel(xgrid_0=indici_A[0], ygrid_0=indici_A[1]).sel(lv_ISBL0=p)
            punto_B = ds[nome_variabile_pynio].isel(xgrid_0=indici_B[0], ygrid_0=indici_B[1]).sel(lv_ISBL0=p)
            punto_C = ds[nome_variabile_pynio].isel(xgrid_0=indici_C[0], ygrid_0=indici_C[1]).sel(lv_ISBL0=p)
            punto_D = ds[nome_variabile_pynio].isel(xgrid_0=indici_D[0], ygrid_0=indici_D[1]).sel(lv_ISBL0=p)

        elif nome_indice_pressione == 'lv_ISBL1':
            punto_A = ds[nome_variabile_pynio].isel(xgrid_0=indici_A[0], ygrid_0=indici_A[1]).sel(lv_ISBL1=p)
            punto_B = ds[nome_variabile_pynio].isel(xgrid_0=indici_B[0], ygrid_0=indici_B[1]).sel(lv_ISBL1=p)
            punto_C = ds[nome_variabile_pynio].isel(xgrid_0=indici_C[0], ygrid_0=indici_C[1]).sel(lv_ISBL1=p)
            punto_D = ds[nome_variabile_pynio].isel(xgrid_0=indici_D[0], ygrid_0=indici_D[1]).sel(lv_ISBL1=p)

        else:
            err = f'{nome_indice_pressione} che ho trovato non è tra le possibilità.'
            raise Exception(err)

        ### !!! I livelli in pressione del Bolam sono in Pa. Li converto in hPa per essere coerente anche con GFS e ECWMF
        p = int(p / 100)

        df_p = pd.DataFrame(
            {
                f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_A": np.squeeze(punto_A.values),
                f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_B": np.squeeze(punto_B.values),
                f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_C": np.squeeze(punto_C.values),
                f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_D": np.squeeze(punto_D.values),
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
cartella_HD     = '/media/daniele/Caradhras'
cartella_output = '/media/daniele/Caradhras/Estrazioni_AIxtreme'
regione         = 'Liguria'
modello         = 'BOLAM08'
shuffola_date   = False

if not os.path.exists(cartella_HD):
    cartella_HD = '/mnt/ARC_STORICO'

lista_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')

if shuffola_date:
    random.seed(id_script)
    lista_date = [str(x) for x in lista_date]
    random.shuffle(lista_date)
    lista_date = pd.to_datetime(lista_date)

### Vedi i .ctl per i dettagli
dizionario_nomi_variabili = {
    'TMP_P0_L1_GRLL0': 'ts',
    'TMP_P0_L100_GRLL0': 't', # profilo verticale
    'TMP_P0_L103_GRLL0': 't2',
    'EPOT_P0_L100_GRLL0': 'thetae',
    'LAPR_P0_L1_GRLL0': 'lr',
    'LHTFL_P0_L1_GRLL0': 'slhf',
    'SHTFL_P0_L1_GRLL0': 'sshf',
    'SPFH_P0_L100_GRLL0': 'q', # profilo verticale
    'RH_P0_L103_GRLL0': 'r2',
    'UGRD_P0_L100_GRLL0': 'u', # profilo verticale
    'UGRD_P0_L103_GRLL0': 'u10',
    'VGRD_P0_L100_GRLL0': 'v', # profilo verticale
    'VGRD_P0_L103_GRLL0': 'v10',
    'VVEL_P0_L100_GRLL0': 'w', # profilo verticale
    'PVORT_P0_L100_GRLL0': 'pv', # profilo verticale
    'PRMSL_P0_L101_GRLL0': 'mslp',
    'HGT_P0_L100_GRLL0': 'gh', # profilo verticale
    'TCDC_P0_L1_GRLL0': 'tcc100',
    'HCDC_P0_L1_GRLL0': 'hcc100',
    'MCDC_P0_L1_GRLL0': 'mcc100',
    'LCDC_P0_L1_GRLL0': 'lcc100',
    'CAPE_P0_L1_GRLL0': 'cape',
    'APCP_P8_L1_GRLL0_acc3h': 'tp3',
    'ACPCP_P8_L1_GRLL0_acc3h': 'cp3',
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

for data in lista_date:
    t_inizio = time.time()

    cartella_file_grib = f'{cartella_HD}/BOLAM/{data.year}/{data.month:02d}/{data.day:02d}'
    nome_file_grib = f'bo08_{data.year}{data.month:02d}{data.day:02d}00.grib2'
    nome_file_output = f'{data.year}_{data.month:02d}_{data.day:02d}_{data.hour:02d}-{data.minute:02d}-{data.second:02d}'

    try:
        print(f'\nApro il file {cartella_file_grib}/{nome_file_grib}')
        t1 = time.time()
        ds = xr.open_mfdataset(f'{cartella_file_grib}/{nome_file_grib}', engine='pynio')
        t2 = time.time()
        print(f'tempo di apertura: {t2-t1} secondi\n')
    except OSError:
        # print(f'Non esiste il file {nome_file_grib} in {cartella_file_grib}. Continuo.')
        continue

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

    cartella_output_modello = f'{cartella_output}/{regione}/{modello}'
    os.makedirs(cartella_output_modello, exist_ok=True)

    np_latitudini = ds['gridlat_0'].values
    np_longitudini = ds['gridlon_0'].values

    for stazione in df_coordinate.index:

        cartella_output_stazione = f'{cartella_output_modello}/{stazione}'
        os.makedirs(cartella_output_stazione, exist_ok=True)

        ''' Vecchio metodo
        lat_stazione = df_coordinate.loc[stazione, 'Latitude']
        lon_stazione = df_coordinate.loc[stazione, 'Longitude']
        # print(f'Latitude stazione:  {lat_stazione}')
        # print(f'Longitude stazione: {lon_stazione}\n')
        
        distanze = (np.abs(np_longitudini - lon_stazione) + np.abs(np_latitudini - lat_stazione))

        ### Punto più vicino (A)
        indici_punto_A = np.where(distanze == np.min(distanze))
        lat_punto_A, lon_punto_A = np_latitudini[indici_punto_A][0], np_longitudini[indici_punto_A][0]
        # print(f'Latitude e indice del punto A:  {lat_punto_A}, {indici_punto_A}')
        # print(f'Longitude e indice del punto A: {lon_punto_A}, {indici_punto_A}\n')
        distanze[indici_punto_A] = 999
        
        ### Secondo più vicino (B)
        indici_punto_B = np.where(distanze == np.min(distanze))
        lat_punto_B, lon_punto_B = np_latitudini[indici_punto_B][0], np_longitudini[indici_punto_B][0]
        # print(f'Latitude e indice del punto B:  {lat_punto_B}, {indici_punto_B}')
        # print(f'Longitude e indice del punto B: {lon_punto_B}, {indici_punto_B}\n')
        distanze[indici_punto_B] = 999
        
        ### Terzo più vicino (C)
        indici_punto_C = np.where(distanze == np.min(distanze))
        lat_punto_C, lon_punto_C = np_latitudini[indici_punto_C][0], np_longitudini[indici_punto_C][0]
        # print(f'Latitude e indice del punto C:  {lat_punto_C}, {indici_punto_C}')
        # print(f'Longitude e indice del punto C: {lon_punto_C}, {indici_punto_C}\n')
        distanze[indici_punto_C] = 999
        
        ### Quarto più vicino (D)
        indici_punto_D = np.where(distanze == np.min(distanze))
        lat_punto_D, lon_punto_D = np_latitudini[indici_punto_D][0], np_longitudini[indici_punto_D][0]
        # print(f'Latitude e indice del punto D:  {lat_punto_D}, {indici_punto_D}')
        # print(f'Longitude e indice del punto D: {lon_punto_D}, {indici_punto_D}\n')
        distanze[indici_punto_D] = 999 # in realtà non serve per D
        '''

        ### Punto più vicino (A)
        indici_punto_A = df_coordinate.loc[stazione, 'indice_lat_A'].split('_')
        indici_punto_A = np.array([int(indici_punto_A[0]), int(indici_punto_A[1])])

        ### Secondo più vicino (B)
        indici_punto_B = df_coordinate.loc[stazione, 'indice_lat_B'].split('_')
        indici_punto_B = np.array([int(indici_punto_B[0]), int(indici_punto_B[1])])

        ### Terzo più vicino (C)
        indici_punto_C = df_coordinate.loc[stazione, 'indice_lat_C'].split('_')
        indici_punto_C = np.array([int(indici_punto_C[0]), int(indici_punto_C[1])])

        ### Quarto più vicino (D)
        indici_punto_D = df_coordinate.loc[stazione, 'indice_lat_D'].split('_')
        indici_punto_D = np.array([int(indici_punto_D[0]), int(indici_punto_D[1])])

        ### Estrazione
        for nome_variabile in dizionario_nomi_variabili:
            nome_variabile_corto = dizionario_nomi_variabili[nome_variabile]

            ### Check se la variabile è nel file
            if nome_variabile not in list(ds.variables):
                print(f'La variabile {nome_variabile} ({nome_variabile_corto}) non esiste nel file {nome_file_grib}. Continuo.')
                continue

            cartella_output_variabile = f'{cartella_output_stazione}/{nome_variabile_corto}'
            os.makedirs(cartella_output_variabile, exist_ok=True)

            ### Check se il file estratto esiste già
            if os.path.exists(f'{cartella_output_variabile}/{nome_file_output}.csv'):
                print(f'Il file {nome_file_output}.csv della variabile {nome_variabile_corto} esiste già in {cartella_output_stazione}. Continuo.')
                continue

            print(f'{modello} - {data} [{list(lista_date).index(data)+1}/{len(lista_date)}] - {stazione} [{list(df_coordinate.index).index(stazione)+1}/{len(df_coordinate)}] - {nome_variabile_corto} [{list(dizionario_nomi_variabili.values()).index(nome_variabile_corto)+1}/{len(list(dizionario_nomi_variabili.values()))}]')
            
            try:
                if nome_variabile not in ['TMP_P0_L100_GRLL0', 'SPFH_P0_L100_GRLL0', 'UGRD_P0_L100_GRLL0', 'VGRD_P0_L100_GRLL0', 'VVEL_P0_L100_GRLL0', 'PVORT_P0_L100_GRLL0', 'HGT_P0_L100_GRLL0']:
                    df_variabile = f_variabile_livello_singolo_BOLAM08(nome_variabile, indici_punto_A, indici_punto_B, indici_punto_C, indici_punto_D)

                else:
                    df_variabile = f_variabile_livello_pressione_BOLAM08(nome_variabile, indici_punto_A, indici_punto_B, indici_punto_C, indici_punto_D)
            except IndexError:
                print(f'\n*** Problemi con il file {nome_file_grib} alla variabile {nome_variabile}. Continuo. ')
                continue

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
