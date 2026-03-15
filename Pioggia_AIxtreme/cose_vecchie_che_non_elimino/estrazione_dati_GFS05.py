'''
Descrizione:
    
    estrazione dei punti stazione sulla Liguria dal modello GFS (0.5°)

    Il grib generico è:
        gfsWorld_YYYYMMDD00.grib2

'''

import os
import time

import numpy as np
import xarray as xr
import pandas as pd

import matplotlib.pyplot as plt

from datetime import timedelta

plt.rc('font', family='Helvetica', weight='normal', size=8)

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')

def f_variabile_livello_singolo_GFS05(nome_variabile_pynio, lat_A, lat_B, lat_C, lat_D, lon_A, lon_B, lon_C, lon_D):
    
    nome_indice_temporale = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'time' in s][0]]
    indice_tempo = [data + pd.DateOffset(seconds=x) for x in (ds[nome_indice_temporale] / np.timedelta64(1, 's')).values]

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
        }, index = indice_tempo)
    
    return df


def f_variabile_livello_pressione_GFS05(nome_variabile_pynio, lat_A, lat_B, lat_C, lat_D, lon_A, lon_B, lon_C, lon_D):

    nome_indice_temporale = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'time' in s][0]]
    indice_tempo = [data + pd.DateOffset(seconds=x) for x in (ds[nome_indice_temporale] / np.timedelta64(1, 's')).values]

    df = pd.DataFrame(index=indice_tempo)

    nome_indice_pressione = list(ds[nome_variabile_pynio].coords)[[i for i, s in enumerate(list(ds[nome_variabile_pynio].coords)) if 'ISBL' in s][0]]
    
    for p in ds[nome_indice_pressione].values[::-1]:
        
        if p in [2000.]: # i livelli così in alto non li estraggo
            continue
        
        punto_A = ds[nome_variabile_pynio].sel(lat_0=lat_A, lon_0=lon_A, lv_ISBL0=p)
        punto_B = ds[nome_variabile_pynio].sel(lat_0=lat_B, lon_0=lon_B, lv_ISBL0=p)
        punto_C = ds[nome_variabile_pynio].sel(lat_0=lat_C, lon_0=lon_C, lv_ISBL0=p)
        punto_D = ds[nome_variabile_pynio].sel(lat_0=lat_D, lon_0=lon_D, lv_ISBL0=p)
        p = f'{int(p)/100}'

        df_p = pd.DataFrame(
            {
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_A": punto_A.values,
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_B": punto_B.values,
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_C": punto_C.values,
            f"{dizionario_nomi_variabili[nome_variabile_pynio]}_{p}_D": punto_D.values,
            }, index = indice_tempo)
    
        df = pd.concat([df, df_p], axis=1)

    return df


def printa_tempo_elapsed(t_inizio, t_fine, nota=None):
    elapsed_tempo = timedelta(seconds=t_fine-t_inizio)
    if nota:
        print(f'\n>>> {nota}: {elapsed_tempo.days:01} day, {elapsed_tempo.seconds//3600:02}:{elapsed_tempo.seconds//60%60:02}:{elapsed_tempo.seconds%60:02}')
    else:
        print(f'\n>>> {elapsed_tempo.days:01} day, {elapsed_tempo.seconds//3600:02}:{elapsed_tempo.seconds//60%60:02}:{elapsed_tempo.seconds%60:02}')
        

#%%

cartella_lavoro = '/home/daniele/ARPAL/Pioggia_AIxtreme'
cartella_HD     = '/mnt/ARC_STORICO'
cartella_output = '/media/daniele/Caradhras/Estrazioni_AIxtreme'
regione         = 'Liguria'
modello         = 'GFS'

cartella_csv_stazioni = f'/home/daniele/ARPAL/Dati_progetto_ARPAL_Mazzino/{regione}/Dati_postprocessati'

df_coordinate = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_{regione}.csv', index_col=0)

lista_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')

for data in lista_date:
    t_inizio = time.time()
    
    cartella_file_grib = f'{cartella_HD}/{modello}/{data.year}/{data.month:02d}/{data.day:02d}'
    nome_file_grib = f'gfsWorld_{data.year}{data.month:02d}{data.day:02d}00.grib2'
    nome_file_output = f'{data.year}_{data.month:02d}_{data.day:02d}_{data.hour:02d}-{data.minute:02d}-{data.second:02d}'
    
    try:
        t1 = time.time()
        ds = xr.open_mfdataset(f'{cartella_file_grib}/{nome_file_grib}', engine='pynio')
        t2 = time.time()
        # print(f'tempo di apertura: {t2-t1} secondi\n')
    except OSError:
        # print(f'Non esiste il file {nome_file_grib} in {cartella_file_grib}. Continuo.')
        continue
    sss
    ''' Studio della griglia
    import cartopy
    
    np_latitudini = ds['lat_0'].values
    np_longitudini = ds['lon_0'].values
    
    ax = plt.axes(projection=cartopy.crs.PlateCarree())
    ax.add_feature(cartopy.feature.BORDERS, lw=0.5)
    ax.coastlines(lw=0.5)
    # ax.set_extent([2, 20, 34, 50]) # ecita
    ax.set_extent([6.6, 14, 42.2, 47.2]) # Nord
    # ax.set_extent([7.2, 10.3, 43.6, 45]) # Liguria
        
    ### Liguria
    for i in np_longitudini:
        for j in np_latitudini:
            plt.plot(i, j, markersize=5, marker='.', c='tab:blue', alpha=1, markeredgecolor='none')
    
    plt.scatter(df_coordinate['Longitude'], df_coordinate['Latitude'], c='tab:orange', s=0.8)
        
    plt.title('GFS 0.5')
    
    plt.show()
    plt.close()
    '''
    
    ### Dimensions
    # for i in ds.dims:
    #     print(f'\n--- Dimensione: {i}, Shape: {ds[i].shape}')
    #     print(f'\n    {ds[i].coords}')
    #     print(f'\n    Attributi: {ds[i].attrs}\n')
    
    # print('###################')
    # print('###################')
    # print('###################')
    
    ### Variabili
    # for i in ds.variables:
    #     print(f'\n--- Variabile: {i}, Shape: {ds[i].shape}')
    #     print(f'\n      {ds[i].coords}')
    #     print(f'\n      {ds[i].attrs}')

    cartella_output_modello = f'{cartella_output}/{regione}/{modello}05'
    os.makedirs(cartella_output_modello, exist_ok=True)
    
    np_latitudini = ds['lat_0'].values
    np_longitudini = ds['lon_0'].values

    for stazione in df_coordinate.index:
        
        cartella_output_stazione = f'{cartella_output_modello}/{stazione}'
        os.makedirs(cartella_output_stazione, exist_ok=True)
        
        lat_stazione = df_coordinate.loc[stazione, 'Latitude']
        lon_stazione = df_coordinate.loc[stazione, 'Longitude']
        # print(f'Latitude stazione:  {lat_stazione}')
        # print(f'Longitude stazione: {lon_stazione}\n')
    
        distanze_punti_latitudini  = np.abs(np_latitudini - lat_stazione)
        distanze_punti_longitudini = np.abs(np_longitudini - lon_stazione)

        df_distanze_latitudine  = pd.DataFrame({'distanze': distanze_punti_latitudini})
        df_distanze_longitudini = pd.DataFrame({'distanze': distanze_punti_longitudini})
        
        df_distanze_latitudine = df_distanze_latitudine.sort_values(['distanze'])
        df_distanze_latitudine = df_distanze_latitudine.sort_values(['distanze'])
        
        ### Punto più vicino (A)
        lat_punto_A, indice_lat_punto_A = np_latitudini[df_distanze_latitudine.index[0]], df_distanze_latitudine.index[0] 
        lon_punto_A, indice_lon_punto_A = np_longitudini[df_distanze_longitudini.index[0]], df_distanze_longitudini.index[0]
        # print(f'Latitude e indice del punto A:  {lat_punto_A}, {indice_lat_punto_A}')
        # print(f'Longitude e indice del punto A: {lon_punto_A}, {indice_lon_punto_A}\n')
        
        ### Secondo più vicino (B)
        lat_punto_B, indice_lat_punto_B = np_latitudini[df_distanze_latitudine.index[1]], df_distanze_latitudine.index[1] 
        lon_punto_B, indice_lon_punto_B = np_longitudini[df_distanze_longitudini.index[1]], df_distanze_longitudini.index[1]
        # print(f'Latitude e indice del punto B:  {lat_punto_B}, {indice_lat_punto_B}')
        # print(f'Longitude e indice del punto B: {lon_punto_B}, {indice_lon_punto_B}\n')
        
        ### Terzo più vicino (C)
        lat_punto_C, indice_lat_punto_C = np_latitudini[df_distanze_latitudine.index[2]], df_distanze_latitudine.index[2] 
        lon_punto_C, indice_lon_punto_C = np_longitudini[df_distanze_longitudini.index[2]], df_distanze_longitudini.index[2]
        # print(f'Latitude e indice del punto C:  {lat_punto_C}, {indice_lat_punto_C}')
        # print(f'Longitude e indice del punto C: {lon_punto_C}, {indice_lon_punto_C}\n')

        ### Quarto più vicino (D)
        lat_punto_D, indice_lat_punto_D = np_latitudini[df_distanze_latitudine.index[3]], df_distanze_latitudine.index[3] 
        lon_punto_D, indice_lon_punto_D = np_longitudini[df_distanze_longitudini.index[3]], df_distanze_longitudini.index[3]
        # print(f'Latitude e indice del punto D:  {lat_punto_D}, {indice_lat_punto_D}')
        # print(f'Longitude e indice del punto D: {lon_punto_D}, {indice_lon_punto_D}\n')

        ### Estrazione
        ### Vedi i .ctl per i dettagli
        dizionario_nomi_variabili = {
            'TMP_P0_L100_GLL0': 't', # profilo verticale
            'TMP_P0_L103_GLL0': 't2',
            'RH_P0_L100_GLL0': 'r', # profilo verticale
            'RH_P0_L103_GLL0': 'r2',
            'UGRD_P0_L6_GLL0': 'us',
            'UGRD_P0_L100_GLL0': 'u', # profilo verticale
            'UGRD_P0_L103_GLL0': 'u10',
            'VGRD_P0_L6_GLL0': 'vs',
            'VGRD_P0_L100_GLL0': 'v', # profilo verticale
            'VGRD_P0_L103_GLL0': 'v10',
            'PRMSL_P0_L101_GLL0': 'mslp',
            'HGT_P0_L100_GLL0': 'gh', # profilo verticale
            'HGT_P0_L109_GLL0': 'ghtrop',
            'TCDC_P0_L244_GLL0': 'tcc100',
            'CAPE_P0_L1_GLL0': 'cape',
            'APCP_P8_L1_GLL0_acc6h': 'tp6',
            }

        for nome_variabile in dizionario_nomi_variabili:
            nome_variabile_corto = dizionario_nomi_variabili[nome_variabile]

            ### Check se la variabile è nel file
            if nome_variabile not in list(ds.variables):
                # print(f'La variabile {nome_variabile} ({nome_variabile_corto}) non esiste nel file {nome_file_grib}. Continuo.')
                continue

            cartella_output_variabile = f'{cartella_output_stazione}/{nome_variabile_corto}'
            os.makedirs(cartella_output_variabile, exist_ok=True)
            
            ### Check se il file estratto esiste già
            if os.path.exists(f'{cartella_output_variabile}/{nome_file_output}.csv'):
                # print(f'Il file {nome_file_output}.csv della variabile {nome_variabile_corto} esiste già in {cartella_output_stazione}. Continuo.')
                continue

            # print(f'{modello} 0.5 - {data} [{list(lista_date).index(data)+1}/{len(lista_date)}] - {stazione} [{list(df_coordinate.index).index(stazione)+1}/{len(df_coordinate)}] - {nome_variabile_corto} [{list(dizionario_nomi_variabili.values()).index(nome_variabile_corto)+1}/{len(list(dizionario_nomi_variabili.values()))}]')
            
            if nome_variabile not in ['TMP_P0_L100_GLL0', 'RH_P0_L100_GLL0', 'UGRD_P0_L100_GLL0', 'VGRD_P0_L100_GLL0', 'HGT_P0_L100_GLL0']:
                df_variabile = f_variabile_livello_singolo_GFS05(nome_variabile, lat_punto_A, lat_punto_B, lat_punto_C, lat_punto_D, lon_punto_A, lon_punto_B, lon_punto_C, lon_punto_D)
                
            else:
                df_variabile = f_variabile_livello_pressione_GFS05(nome_variabile, lat_punto_A, lat_punto_B, lat_punto_C, lat_punto_D, lon_punto_A, lon_punto_B, lon_punto_C, lon_punto_D)

            df_variabile.to_csv(f'{cartella_output_variabile}/{nome_file_output}.csv', mode='w', header=True, index=True, na_rep=np.nan)

    printa_tempo_elapsed(t_inizio, time.time(), nota=f'Tempo impiegato per {data} [{list(lista_date).index(data)+1}/{len(lista_date)}]')

print('\n\nDone')
