'''
Descrizione:
    
    estrazione dei punti stazione sulla Liguria dal modello ECMWF-HRES (ecita)

    Di ECMWF a me interessa sostanzialmente l'ecita, il cui grib generico è:
        ecmf_0.1_YYYYMMDD00_181x161_2_20_34_50_undef_undef.grb
        
    rsync -ahvvPu --stats dcarnevale@linuxge.ge.infn.it:/project/meteo/DanieleC/Estrazioni_AIxtreme/Liguria/ECMWF /media/daniele/Caradhras/Estrazioni_AIxtreme/Liguria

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


def f_variabile_livello_singolo_ECMWF(nome_variabile_pynio, lat_A, lat_B, lat_C, lat_D, lon_A, lon_B, lon_C, lon_D):

    try:
        nome_indice_temporale = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'time' in s][0]]
    except IndexError:
        print('\n****************************************************')
        print('* PROBLEMA NEL FILE. MANCA LA VARIABILE TEMPORALE. *')
        print('****************************************************\n')
        return 'errore'

    indice_tempo = [data + pd.DateOffset(seconds=x) for x in (ds[nome_indice_temporale] / np.timedelta64(1, 's')).values]

    punto_A = ds[nome_variabile_pynio].sel(g0_lat_1=lat_A, g0_lon_2=lon_A)
    punto_B = ds[nome_variabile_pynio].sel(g0_lat_1=lat_B, g0_lon_2=lon_B)
    punto_C = ds[nome_variabile_pynio].sel(g0_lat_1=lat_C, g0_lon_2=lon_C)
    punto_D = ds[nome_variabile_pynio].sel(g0_lat_1=lat_D, g0_lon_2=lon_D)

    df = pd.DataFrame(
        {
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_A": punto_A.values,
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_B": punto_B.values,
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_C": punto_C.values,
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_D": punto_D.values,
        }, index=indice_tempo)

    return df


def f_variabile_livello_pressione_ECMWF(nome_variabile_pynio, lat_A, lat_B, lat_C, lat_D, lon_A, lon_B, lon_C, lon_D):

    try:
        nome_indice_temporale = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'time' in s][0]]
    except IndexError:
        print('\n****************************************************')
        print('* PROBLEMA NEL FILE. MANCA LA VARIABILE TEMPORALE. *')
        print('****************************************************\n')
        return 'errore'

    indice_tempo = [data + pd.DateOffset(seconds=x) for x in (ds[nome_indice_temporale] / np.timedelta64(1, 's')).values]

    df = pd.DataFrame(index=indice_tempo)

    nome_indice_pressione = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'ISBL' in s][0]]

    for p in ds[nome_indice_pressione].values[::-1]:

        if p in np.arange(0, 300, 1): # i livelli così in alto non li estraggo
            continue

        if nome_indice_pressione == 'lv_ISBL4':
            punto_A = ds[nome_variabile_pynio].sel(g0_lat_1=lat_A, g0_lon_2=lon_A, lv_ISBL4=p)
            punto_B = ds[nome_variabile_pynio].sel(g0_lat_1=lat_B, g0_lon_2=lon_B, lv_ISBL4=p)
            punto_C = ds[nome_variabile_pynio].sel(g0_lat_1=lat_C, g0_lon_2=lon_C, lv_ISBL4=p)
            punto_D = ds[nome_variabile_pynio].sel(g0_lat_1=lat_D, g0_lon_2=lon_D, lv_ISBL4=p)

        elif nome_indice_pressione == 'lv_ISBL5':
            punto_A = ds[nome_variabile_pynio].sel(g0_lat_1=lat_A, g0_lon_2=lon_A, lv_ISBL5=p)
            punto_B = ds[nome_variabile_pynio].sel(g0_lat_1=lat_B, g0_lon_2=lon_B, lv_ISBL5=p)
            punto_C = ds[nome_variabile_pynio].sel(g0_lat_1=lat_C, g0_lon_2=lon_C, lv_ISBL5=p)
            punto_D = ds[nome_variabile_pynio].sel(g0_lat_1=lat_D, g0_lon_2=lon_D, lv_ISBL5=p)

        elif nome_indice_pressione == 'lv_ISBL6':
            punto_A = ds[nome_variabile_pynio].sel(g0_lat_1=lat_A, g0_lon_2=lon_A, lv_ISBL6=p)
            punto_B = ds[nome_variabile_pynio].sel(g0_lat_1=lat_B, g0_lon_2=lon_B, lv_ISBL6=p)
            punto_C = ds[nome_variabile_pynio].sel(g0_lat_1=lat_C, g0_lon_2=lon_C, lv_ISBL6=p)
            punto_D = ds[nome_variabile_pynio].sel(g0_lat_1=lat_D, g0_lon_2=lon_D, lv_ISBL6=p)

        elif nome_indice_pressione == 'lv_ISBL7':
            punto_A = ds[nome_variabile_pynio].sel(g0_lat_1=lat_A, g0_lon_2=lon_A, lv_ISBL7=p)
            punto_B = ds[nome_variabile_pynio].sel(g0_lat_1=lat_B, g0_lon_2=lon_B, lv_ISBL7=p)
            punto_C = ds[nome_variabile_pynio].sel(g0_lat_1=lat_C, g0_lon_2=lon_C, lv_ISBL7=p)
            punto_D = ds[nome_variabile_pynio].sel(g0_lat_1=lat_D, g0_lon_2=lon_D, lv_ISBL7=p)

        elif nome_indice_pressione == 'lv_ISBL8':
            punto_A = ds[nome_variabile_pynio].sel(g0_lat_1=lat_A, g0_lon_2=lon_A, lv_ISBL8=p)
            punto_B = ds[nome_variabile_pynio].sel(g0_lat_1=lat_B, g0_lon_2=lon_B, lv_ISBL8=p)
            punto_C = ds[nome_variabile_pynio].sel(g0_lat_1=lat_C, g0_lon_2=lon_C, lv_ISBL8=p)
            punto_D = ds[nome_variabile_pynio].sel(g0_lat_1=lat_D, g0_lon_2=lon_D, lv_ISBL8=p)

        else:
            err = f'{nome_indice_pressione} che ho trovato non è tra le possibilità.'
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
cartella_HD     = '/media/daniele/Moria'
cartella_output = '/media/daniele/Caradhras/Estrazioni_AIxtreme'
regione         = 'Liguria'
modello         = 'ECMWF'
shuffola_date   = False

if not os.path.exists(cartella_HD):
    cartella_HD = '/mnt/ARC_STORICO'

lista_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')

if shuffola_date:
    random.seed(id_script)
    lista_date = [str(x) for x in lista_date]
    random.shuffle(lista_date)
    lista_date = pd.to_datetime(lista_date)

# Vedi i .ctl per i dettagli
dizionario_nomi_variabili = {
    # 'PT_GDS0_PVL': 'thtrop',
    # 'CAPE_GDS0_SFC': 'cape',
    # # 'MX2T6_GDS0_SFC': 'mx2t6sfc',
    # # 'MN2T6_GDS0_SFC': 'mn2t6sfc',
    # # 'MX2T3_GDS0_SFC': 'mx2t3sfc',
    # # 'MN2T3_GDS0_SFC': 'mn2t3sfc',
    # # 'Z_GDS0_SFC': 'zsfc', # è l'orografia
    # 'Z_GDS0_PVL': 'ztrop',
    # 'T_GDS0_ISBL': 't', # profilo verticale
    # 'U_GDS0_ISBL': 'u', # profilo verticale
    # 'V_GDS0_ISBL': 'v', # profilo verticale
    # 'Q_GDS0_ISBL': 'q', # profilo verticale
    # 'SP_GDS0_SFC': 'sp',
    # 'W_GDS0_ISBL': 'w', # profilo verticale
    # 'TCW_GDS0_SFC': 'tcw',
    'CP_GDS0_SFC': 'cp',
    # 'MSL_GDS0_SFC': 'mslp',
    # 'GH_GDS0_ISBL': 'gh', # profilo verticale
    # 'TCC_GDS0_SFC': 'tcc',
    # '10U_GDS0_SFC': 'u10',
    # '10V_GDS0_SFC': 'v10',
    # '2T_GDS0_SFC': 't2',
    # '2D_GDS0_SFC': 'td2',
    # 'LCC_GDS0_SFC': 'lcc',
    # 'MCC_GDS0_SFC': 'mcc',
    # 'HCC_GDS0_SFC': 'hcc',
    'TP_GDS0_SFC': 'tp',
    # 'SKT_GDS0_SFC': 'smlt',
    # 'CIN_GDS0_SFC': 'cin',
    # 'DEG0L_GDS0_SFC': 'zerot',
    # '10FG3_GDS0_SFC': 'fg10',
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

''' ISSUES

- Il file del 2021-04-08 "/mnt/ARC_STORICO/ECMWF/2021/04/08/ecmf_0.1_2021040800_181x161_2_20_34_50_undef_undef.grb"
  ha dei problemi e non riesco a leggerlo correttamente ## !! Sembra che sia riuscito a leggerlo. Forse era miniera che dava dei problemi

- Le variabili [fg10, mn2t3sfc, mx2t3sfc, mn2t6sfc, mx2t6sfc] non riesco ad estrarle tutte. Le ho escluse ed eliminate.

'''

# ### Controllo approfondito delle date già fatte da passare al primo ciclo for
# if os.path.exists(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv'):
#     print('Esiste il file odierno delle date da processare.')
#     lista_date = pd.read_csv(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv', index_col=0, parse_dates=True).index
# else:
#     str_lista_date = [str(x) for x in lista_date]
#     for data in lista_date:
#         # fmt_data = f"{data.split('-')[0]}_{data.split('-')[1]}_{data.split('-')[2].split()[0]}_00-00-00"
#         fmt_data = f"{data.year}_{data.month:02d}_{data.day:02d}_00-00-00"
    
#         for stazione in df_coordinate.index:
#             # print(stazione, data)
    
#             for var in dizionario_nomi_variabili.values():
#                 # print(stazione, data, var)
#                 lista_condizioni = []
#                 if os.path.exists(f'{cartella_output}/{regione}/{modello}/{stazione}/{var}/{fmt_data}.csv'):
#                     lista_condizioni.append(True)
#                 else:
#                     lista_condizioni.append(False)
    
#         if all(lista_condizioni):
#             # print(f'La data {data} è stata totalmente estratta.')
#             str_lista_date.remove(str(data))
#         else:
#             print(f'*** La data {data} va ancora finita di processare.')
    
#     lista_date = [pd.to_datetime(x) for x in str_lista_date]
#     pd.DataFrame(index=lista_date).to_csv(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv')


for data in lista_date:
    t_inizio = time.time()

    cartella_file_grib = f'{cartella_HD}/{modello}/{data.year}/{data.month:02d}/{data.day:02d}'
    nome_file_grib = f'ecmf_0.1_{data.year}{data.month:02d}{data.day:02d}00_181x161_2_20_34_50_undef_undef.grb'
    nome_file_output = f'{data.year}_{data.month:02d}_{data.day:02d}_{data.hour:02d}-{data.minute:02d}-{data.second:02d}'

    try:
        t1 = time.time()
        ds = xr.open_mfdataset(f'{cartella_file_grib}/{nome_file_grib}', engine='pynio')
        t2 = time.time()
        # print(f'tempo di apertura: {t2-t1} secondi\n')
    except OSError:
        print(f'Non esiste il file {nome_file_grib} in {cartella_file_grib}. Continuo.')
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

    for stazione in df_coordinate.index:

        cartella_output_stazione = f'{cartella_output_modello}/{stazione}'
        os.makedirs(cartella_output_stazione, exist_ok=True)

        ### Punto più vicino (A)
        lat_punto_A = np.round(df_coordinate.loc[stazione, 'lat_A'], 1)
        lon_punto_A = np.round(df_coordinate.loc[stazione, 'lon_A'], 1)

        ### Secondo più vicino (B)
        lat_punto_B = np.round(df_coordinate.loc[stazione, 'lat_B'], 1)
        lon_punto_B = np.round(df_coordinate.loc[stazione, 'lon_B'], 1)

        ### Terzo più vicino (C)
        lat_punto_C = np.round(df_coordinate.loc[stazione, 'lat_C'], 1)
        lon_punto_C = np.round(df_coordinate.loc[stazione, 'lon_C'], 1)

        ### Quarto più vicino (D)
        lat_punto_D = np.round(df_coordinate.loc[stazione, 'lat_D'], 1)
        lon_punto_D = np.round(df_coordinate.loc[stazione, 'lon_D'], 1)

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
            # if os.path.exists(f'{cartella_output_variabile}/{nome_file_output}.csv'):
            #     print(f'Il file {nome_file_output}.csv della variabile {nome_variabile_corto} esiste già in {cartella_output_stazione}. Continuo.')
            #     continue

            print(f'{modello} - {data} [{list(lista_date).index(data)+1}/{len(lista_date)}] - {stazione} [{list(df_coordinate.index).index(stazione)+1}/{len(df_coordinate)}] - {nome_variabile_corto} [{list(dizionario_nomi_variabili.values()).index(nome_variabile_corto)+1}/{len(list(dizionario_nomi_variabili.values()))}]')

            if 'ISBL' not in nome_variabile:
                df_variabile = f_variabile_livello_singolo_ECMWF(nome_variabile, lat_punto_A, lat_punto_B, lat_punto_C, lat_punto_D, lon_punto_A, lon_punto_B, lon_punto_C, lon_punto_D)
            else:
                df_variabile = f_variabile_livello_pressione_ECMWF(nome_variabile, lat_punto_A, lat_punto_B, lat_punto_C, lat_punto_D, lon_punto_A, lon_punto_B, lon_punto_C, lon_punto_D)

            if not type(df_variabile) == pd.DataFrame:
                continue

            # Arrotondo i valori per risparmiare spazio
            if nome_variabile_corto == 'q':
                df_variabile = df_variabile.astype(float)
            else:
                df_variabile = df_variabile.astype(float).round(2)

            # Prendo solo fino a +48 h
            df_variabile = df_variabile.loc[data:data + pd.DateOffset(hours=48)]

            try:
                df_variabile.to_csv(f'{cartella_output_variabile}/{nome_file_output}.csv', mode='w', header=True, index=True, na_rep=np.nan)
            except FileExistsError:
                continue

    printa_tempo_elapsed(t_inizio, time.time(), nota=f'Tempo impiegato per {data} [{list(lista_date).index(data)+1}/{len(lista_date)}]')

print('\n\nDone')