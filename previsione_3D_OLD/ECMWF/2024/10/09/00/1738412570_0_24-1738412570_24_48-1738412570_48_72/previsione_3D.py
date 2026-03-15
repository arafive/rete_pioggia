"""Script delle previsioni per il campo 3D (tempo, lon, lat)."""

import os
import ast
import pickle
import cfgrib
import rasterio
import configparser

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import cartopy.crs as ccrs
import cartopy.feature as cfeature

from tensorflow.keras.models import load_model
from keras.layers import LeakyReLU

from scipy.ndimage import zoom

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/test/rete_pioggia',
    '/run/media/daniele.carnevale/Daniele2TB/test/rete_pioggia'
]

os.chdir([x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0])
del (lista_possibili_cartelle_lavoro)

from matplotlib import font_manager
font_files = font_manager.findSystemFonts(fontpaths='./Helvetica')
for font_file in font_files:
    font_manager.fontManager.addfont(font_file)

plt.rc('font', family='Helvetica', weight='normal', size=8)

lista_possibili_cartelle_modelli = [
    '/mnt/ARC_STORICO',
    '/media/daniele/Daniele2TB/varie/piccolo_ARC_STORICO'
]

cartella_modelli = [x for x in lista_possibili_cartelle_modelli if os.path.exists(x)][0]
del (lista_possibili_cartelle_modelli)

from funzioni import f_logger
from funzioni import f_log_ciclo_for
from funzioni import f_crea_cartella
from funzioni import f_copia_script_originali
from funzioni import f_dataframe_ds_variabili

#%%
print(r"""
                      _     _                             ____  _____
                     (_)   (_)                           |___ \|  __ \
 _ __  _ __ _____   ___ ___ _  ___  _ __   ___             __) | |  | |      _ __  _   _
| '_ \| '__/ _ \ \ / / / __| |/ _ \| '_ \ / _ \           |__ <| |  | |     | '_ \| | | |
| |_) | | |  __/\ V /| \__ \ | (_) | | | |  __/           ___) | |__| |  _  | |_) | |_| |
| .__/|_|  \___| \_/ |_|___/_|\___/|_| |_|\___|  ______  |____/|_____/  (_) | .__/ \__, |
| |                                             |______|                    | |     __/ |
|_|                                                                         |_|    |___/

""")

logger = f_logger('INFO')

logger.info('CARICO IL FILE config.ini DI QUESTO SCRIPT DI PREVISIONE_3D')

config = configparser.ConfigParser()
config.read('./config.ini')

### Devo ridefinirlo adesso che ho importato il config altrimenti non potrei usare i primi messaggi di info e debug sopra
logger = f_logger(config.get('COMMON', 'livello_minimo_logging'))

dict_modelli_trainati = ast.literal_eval(config.get('PREVISIONE_3D', 'dict_modelli_trainati'))
inizio_run = pd.to_datetime(config.get('PREVISIONE_3D', 'inizio_run'))
# modello = config.get('PREVISIONE_3D', 'modello')
modello = 'ECMWF'
# area = 4.0, 12.82, 42.05, 47.95  # LILAM
area = 7.2, 10.5, 43.2, 45.3  # lig

cartella_estrazioni = f'./estrazione_3D/{modello}/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}/{inizio_run.hour:02d}'
fold_da_ciclare     = [int(x) for x in list(np.arange(1, int(config.get('PREPROCESSING', 'numero_fold')) + 1))]

cartella_output_previsione = f_crea_cartella(f"./previsione_3D/{modello}/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}/{inizio_run.hour:02d}/{'-'.join(dict_modelli_trainati.values())}")
f_copia_script_originali(['./config.ini', './previsione_3D.py', './funzioni.py'], cartella_output_previsione)

dict_param_grib = {
    'ECMWF': {
        'percorso': f'{cartella_modelli}/ECMWF/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}',
        'nome': f'ecmf_0.1_{inizio_run.year}{inizio_run.month:02d}{inizio_run.day:02d}{inizio_run.hour:02d}_181x161_2_20_34_50_undef_undef.grb',
        },

    'BOLAM': {
        'percorso': f'{cartella_modelli}/BOLAM/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}',
        'nome': f'bo08_{inizio_run.year}{inizio_run.month:02d}{inizio_run.day:02d}{inizio_run.day:02d}.grib2',
        },

    'MOLOCH': {
        'percorso': f'{cartella_modelli}/BOLAM/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}', ### In realtà non è sempre vero
        'nome': f'molita15_{inizio_run.year}{inizio_run.month:02d}{inizio_run.day:02d}{inizio_run.day:02d}.grib2',
        }
    }

# %%
#  ___     _
# | _ \___| |_ ___
# |   / -_)  _/ -_)
# |_|_\___|\__\___|

lista_df_estrazioni = os.listdir(f'{cartella_estrazioni}/estrazioni')
lista_tempi         = pd.read_csv(f'{cartella_estrazioni}/estrazioni/{lista_df_estrazioni[0]}', index_col=0, parse_dates=True).index.tolist()

df_lon_2D           = pd.read_csv(f'{cartella_estrazioni}/df_lon_2D.csv', index_col=0)
df_lat_2D           = pd.read_csv(f'{cartella_estrazioni}/df_lat_2D.csv', index_col=0)
df_indici_2D        = pd.read_csv(f'{cartella_estrazioni}/df_indici_2D.csv', index_col=0)

dict_modelli_scaler = {x: {y: {'modello_cla': None, 'modello_reg': None, 'scaler_cla': None, 'scaler_reg': None, 'soglia_migliore': None} for y in dict_modelli_trainati.values()} for x in fold_da_ciclare}

for k in fold_da_ciclare:

    for int_orario, id_modello_trainato in dict_modelli_trainati.items():
        cartella_modello_trainato = f'training/training_{id_modello_trainato}'

        modello_cla = load_model(f'{cartella_modello_trainato}/fold_{k}/modello_cla.keras', custom_objects={'LeakyReLU': LeakyReLU})
        modello_reg = load_model(f'{cartella_modello_trainato}/fold_{k}/modello_reg.keras', custom_objects={'LeakyReLU': LeakyReLU})

        scaler_cla = pickle.load(open(f'{cartella_modello_trainato}/fold_{k}/scaler_cla.pkl', 'rb'))
        scaler_reg = pickle.load(open(f'{cartella_modello_trainato}/fold_{k}/scaler_reg.pkl', 'rb'))

        soglia_migliore = float(pd.read_csv(f'{cartella_modello_trainato}/fold_{k}/df_soglia_migliore.csv', index_col=0).iloc[0, 0])

        dict_modelli_scaler[k][id_modello_trainato]['modello_cla'] = modello_cla
        dict_modelli_scaler[k][id_modello_trainato]['modello_reg'] = modello_reg

        dict_modelli_scaler[k][id_modello_trainato]['scaler_cla'] = scaler_cla
        dict_modelli_scaler[k][id_modello_trainato]['scaler_reg'] = scaler_reg

        dict_modelli_scaler[k][id_modello_trainato]['soglia_migliore'] = soglia_migliore

del (modello_cla, modello_reg, scaler_cla, scaler_reg, soglia_migliore)

###################
###################

for k in fold_da_ciclare:

    if os.path.exists(f'{cartella_output_previsione}/np_previsioni_fold_{k}.pkl'):
        logger.info(f'{cartella_output_previsione}/np_previsioni_fold_{k}.pkl esiste già. Continuo.')
        continue

    np_previsioni = np.full((len(lista_tempi), df_lon_2D.shape[0], df_lon_2D.shape[1]), fill_value=np.nan)

    for i in lista_df_estrazioni:

        df_previsione_reg_mix = pd.DataFrame()
        f_log_ciclo_for([
            [f'{str(inizio_run)} · Fold ', k, fold_da_ciclare],
            ['Dataframe ', i, lista_df_estrazioni]
            ])

        for int_orario, id_modello_trainato in dict_modelli_trainati.items():

            lista_var_usate_nel_training = list(dict_modelli_scaler[k][id_modello_trainato]['scaler_cla'].feature_names_in_)

            indice_lon = int(i.split('_')[3])
            indice_lat = int(i.split('_')[4].split('.')[0])

            if int_orario == '0_24':
                int_range_date = pd.date_range(
                    inizio_run + pd.DateOffset(hours=0),
                    inizio_run + pd.DateOffset(hours=24),
                    freq='3h')

            elif int_orario == '24_48':
                int_range_date = pd.date_range(
                    inizio_run + pd.DateOffset(hours=24),
                    inizio_run + pd.DateOffset(hours=48),
                    freq='3h')

            else:
                int_range_date = pd.date_range(
                    inizio_run + pd.DateOffset(hours=48),
                    lista_tempi[-1],
                    freq='3h')

            df_X = pd.read_csv(f'{cartella_estrazioni}/estrazioni/{i}', index_col=0, parse_dates=True)[lista_var_usate_nel_training].loc[int_range_date]

            # === cla_prob
            X_cla = dict_modelli_scaler[k][id_modello_trainato]['scaler_cla'].transform(df_X)
            previsione_cla_prob = dict_modelli_scaler[k][id_modello_trainato]['modello_cla'].predict(X_cla, verbose=0).squeeze()

            # === cla_soglia
            previsone_cla_soglia = np.where(previsione_cla_prob >= dict_modelli_scaler[k][id_modello_trainato]['soglia_migliore'], 1, 0).squeeze()

            # === reg
            X_reg = dict_modelli_scaler[k][id_modello_trainato]['scaler_reg'].transform(df_X)
            previsione_reg_raw = dict_modelli_scaler[k][id_modello_trainato]['modello_reg'].predict(X_reg, verbose=0).squeeze()
            previsione_reg_mix = np.where(previsone_cla_soglia == 1, previsione_reg_raw, 0)

            df_previsione_reg_mix = pd.concat([df_previsione_reg_mix, pd.DataFrame(previsione_reg_mix, index=int_range_date, columns=['prev'])], axis=0)

        df_previsione_reg_mix = df_previsione_reg_mix[~df_previsione_reg_mix.index.duplicated(keep='first')]

        np_previsioni[:, indice_lon, indice_lat] = df_previsione_reg_mix.values.squeeze()

    with open(f'{cartella_output_previsione}/np_previsioni_fold_{k}.pkl', 'wb') as f:
        pickle.dump(np_previsioni, f)

lista_previsioni = []

for i in [x for x in os.listdir(cartella_output_previsione) if x.startswith('np_')]:
    lista_previsioni.append(pickle.load(open(f'{cartella_output_previsione}/{i}', 'rb')))

np_previsioni_rete_media = np.mean(lista_previsioni, axis=0)
del (lista_previsioni)

# %%
#  ___ ___ __  ____      _____
# | __/ __|  \/  \ \    / / __|
# | _| (__| |\/| |\ \/\/ /| _|
# |___\___|_|  |_| \_/\_/ |_|

percorso_ECMWF = f'{cartella_modelli}/ECMWF/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}'
nome_ECMWF = f'ecmf_0.1_{inizio_run.year}{inizio_run.month:02d}{inizio_run.day:02d}{inizio_run.hour:02d}_181x161_2_20_34_50_undef_undef.grb'

lista_ds_ECMWF = cfgrib.open_datasets(
    f'{percorso_ECMWF}/{nome_ECMWF}',
    backend_kwargs={'indexpath': f'/tmp/{nome_ECMWF}_lista_ds.idx'}
    )

df_attrs_ECMWF = f_dataframe_ds_variabili(lista_ds_ECMWF)
tp_ECMWF = lista_ds_ECMWF[df_attrs_ECMWF.loc['tp', 'id_ds']]['tp'] * 1000  # m in mm
del (lista_ds_ECMWF, df_attrs_ECMWF)

### Seleziono solo i tempi comuni con la rete
lista_tempi_ECMWF = pd.to_datetime(tp_ECMWF['valid_time'].values)
lista_indici_tempi_ECMWF_da_prendere = []

for i, j in zip(range(len(lista_tempi_ECMWF)), lista_tempi_ECMWF):
    if j in lista_tempi:
        lista_indici_tempi_ECMWF_da_prendere.append(i)
del (i, j)

tp_ECMWF = tp_ECMWF.isel(step=lista_indici_tempi_ECMWF_da_prendere)
assert [x == y for x, y in zip(lista_tempi, pd.to_datetime(tp_ECMWF['valid_time'].values))]

# %%
#  __  __  ___  _    ___   ___ _  _
# |  \/  |/ _ \| |  / _ \ / __| || |
# | |\/| | (_) | |_| (_) | (__| __ |
# |_|  |_|\___/|____\___/ \___|_||_|

percorso_MOLOCH = f'{cartella_modelli}/BOLAM/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}'
nome_MOLOCH = f'molita15_{inizio_run.year}{inizio_run.month:02d}{inizio_run.day:02d}{inizio_run.hour:02d}.grib2'

tp3_MOLOCH = xr.open_dataset(f'{percorso_MOLOCH}/{nome_MOLOCH}', engine='cfgrib',
                         filter_by_keys={'discipline': 0, 'parameterCategory': 1, 'parameterNumber': 8},
                         backend_kwargs={'indexpath': f'/tmp/{nome_MOLOCH}_tp3.idx'})
tp3_MOLOCH = tp3_MOLOCH.rename({'unknown': 'tp3'})
tp3_MOLOCH = tp3_MOLOCH['tp3']

lat_MOLOCH = tp3_MOLOCH['latitude'].values
lon_MOLOCH = tp3_MOLOCH['longitude'].values

# %%
#  ___         _
# | _ \__ _ __| |__ _ _ _
# |   / _` / _` / _` | '_|
# |_|_\__,_\__,_\__,_|_|

lista_tempi_radar = pd.date_range(inizio_run, lista_tempi[-1], freq='1h')
lista_percorsi_tiff = []

for t in lista_tempi_radar:
    percorso = f'{cartella_modelli}/RADAR/ARCHIVIO_RADAR_DPC/MCM/{t.year}/{t.month:02d}/{t.day:02d}/mcm1_{t.year}{t.month:02d}{t.day:02d}{t.hour:02d}{t.minute:02d}.tif'
    assert os.path.exists(percorso), f'{percorso} non esiste'
    lista_percorsi_tiff.append(percorso)

del (t, percorso)

dict_radar = {x: None for x in lista_tempi_radar}

for p, t in zip(lista_percorsi_tiff, lista_tempi_radar):

    with rasterio.open(p) as src:
        data      = src.read(1)  # Legge la prima banda

        data[data == -9999.0] = 0

        data_orig = src.read(1)
        data_orig = np.where(data_orig == -9999.0, 0, 1)

        transform = src.transform
        altezza, larghezza = data.shape

    righe, colonne = np.meshgrid(np.arange(altezza), np.arange(larghezza), indexing='ij')

    lon, lat = rasterio.transform.xy(transform, righe, colonne, offset='center')
    lon, lat = np.reshape(lon, (altezza, larghezza)), np.reshape(lat, (altezza, larghezza))

    mask = (lat >= area[2]) & (lat <= area[3]) & (lon >= area[0]) & (lon <= area[1])

    sub_righe, sub_colonne = np.where(mask)
    sub_righe_min, sub_righe_max = sub_righe.min(), sub_righe.max()
    sub_colonne_min, sub_colonne_max = sub_colonne.min(), sub_colonne.max()

    sub_data_2D = data[sub_righe_min:sub_righe_max+1, sub_colonne_min:sub_colonne_max+1]
    sub_lat_2D = lat[sub_righe_min:sub_righe_max+1, sub_colonne_min:sub_colonne_max+1]
    sub_lon_2D = lon[sub_righe_min:sub_righe_max+1, sub_colonne_min:sub_colonne_max+1]

    data_orig = data_orig[sub_righe_min:sub_righe_max+1, sub_colonne_min:sub_colonne_max+1]

    dict_radar[t] = sub_data_2D

del (p, t, lon, lat, mask, sub_data_2D, righe, colonne, data, transform, altezza, larghezza)

# %%
#  _____  _       _
# |  __ \| |     | |
# | |__) | | ___ | |_
# |  ___/| |/ _ \| __|
# | |    | | (_) | |_
# |_|    |_|\___/ \__|

livelli_tp3 = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

lista_colori_cbar = [
    [255, 255, 255], # bianco
    [224, 235, 255],
    [181, 201, 255],
    [142, 178, 255],
    [127, 150, 255],
    [99, 112, 247],
    [0, 159, 30],
    [60, 188, 61],
    [185, 249, 110],
    [255, 249, 20],
    [255, 163, 10],
    [229, 0, 0],
    [189, 0, 0] # rosso
    ]

lista_colori_cbar = [[color/255 for color in liste] for liste in [list(x) for x in lista_colori_cbar]]
mappa_colori = LinearSegmentedColormap.from_list('', lista_colori_cbar)
usa_maschera_radar = False # non funziona su ECMWF e MOLOCH

for ind_t, t in enumerate(lista_tempi):
    time_step = int((t - inizio_run).total_seconds() / 3600)

    # fig, axs = plt.subplots(1, 4, figsize=(14, 4), subplot_kw={'projection': ccrs.PlateCarree()})

    # ax_rete   = axs[0]
    # ax_ECMWF  = axs[1]
    # ax_MOLOCH = axs[2]
    # ax_radar  = axs[3]

    # if not time_step == 48:
    #     continue

    if time_step <= 48:
        fig = plt.figure(figsize=(7, 5))
        spec = mpl.gridspec.GridSpec(ncols=6, nrows=2)
        ax_radar = fig.add_subplot(spec[0, 2:4], projection=ccrs.PlateCarree())
        ax_rete = fig.add_subplot(spec[1, 0:2], projection=ccrs.PlateCarree())
        ax_ECMWF = fig.add_subplot(spec[1, 2:4], projection=ccrs.PlateCarree())
        ax_MOLOCH = fig.add_subplot(spec[1, 4:], projection=ccrs.PlateCarree())

    else:
        fig = plt.figure(figsize=(4, 5))
        spec = mpl.gridspec.GridSpec(ncols=4, nrows=2)
        ax_radar = fig.add_subplot(spec[0, 1:3], projection=ccrs.PlateCarree())
        ax_rete = fig.add_subplot(spec[1, 0:2], projection=ccrs.PlateCarree())
        ax_ECMWF = fig.add_subplot(spec[1, 2:], projection=ccrs.PlateCarree())

    for ax in [ax_rete, ax_ECMWF, ax_MOLOCH, ax_radar]:
        ax.set_extent(area)
        ax.add_feature(cfeature.BORDERS, lw=0.4)
        ax.add_feature(cfeature.COASTLINE, lw=0.4)
        ax.set_aspect('auto', adjustable=None)

    if usa_maschera_radar:
        fig.suptitle(rf'tp [mm/3h] - {t}    $\tau$ = {time_step}h    maschera_radar = True')
    else:
        fig.suptitle(rf'tp [mm/3h] - {t}    $\tau$ = {time_step}h')

    ax_rete.set_title('Rete')
    ax_ECMWF.set_title('ECMWF')
    ax_MOLOCH.set_title('MOLOCH')
    ax_radar.set_title('Radar')

    #########################
    #########################

    righe, colonne = np.where(~np.isnan(np_previsioni_rete_media[0, ...]))
    rig_min, rig_max = righe.min(), righe.max()
    col_min, col_max = colonne.min(), colonne.max()

    tp3_rete = np_previsioni_rete_media[ind_t, rig_min:rig_max + 1, col_min:col_max + 1]

    if ind_t == 0:
        tp3_ECMWF = tp_ECMWF[0]
        tp3_radar = np.zeros((dict_radar[t].shape))
    else:
        tp3_ECMWF = tp_ECMWF[ind_t] - tp_ECMWF[ind_t - 1]

        tp3_radar = np.zeros((dict_radar[t].shape))
        for sub_t in pd.date_range(lista_tempi[ind_t - 1] + pd.DateOffset(hours=1), lista_tempi[ind_t], freq='1h'):
            tp3_radar += dict_radar[sub_t]

    #########################
    #########################

    if usa_maschera_radar:
        maschera_rete = zoom(data_orig, (tp3_rete.shape[0] / data_orig.shape[0], tp3_rete.shape[1] / data_orig.shape[1]), order=0)
        maschera_ECMWF = zoom(data_orig, (tp3_ECMWF.shape[0] / data_orig.shape[0], tp3_ECMWF.shape[1] / data_orig.shape[1]), order=0)

        tp3_rete = np.where(maschera_rete == 1, tp3_rete, np.nan)
        tp3_ECMWF = np.where(maschera_ECMWF == 1, tp3_ECMWF, np.nan)

    #########################
    #########################

    countf_rete = ax_rete.contourf(
        df_lon_2D.values[rig_min:rig_max + 1, col_min:col_max + 1],
        df_lat_2D.values[rig_min:rig_max + 1, col_min:col_max + 1],
        tp3_rete,
        levels=livelli_tp3,
        extend='both',
        cmap=mappa_colori,
        transform=ccrs.PlateCarree()
        )

    count_rete = ax_rete.contour(
        df_lon_2D.values[rig_min:rig_max + 1, col_min:col_max + 1],
        df_lat_2D.values[rig_min:rig_max + 1, col_min:col_max + 1],
        tp3_rete,
        levels=livelli_tp3,
        # extend='both',
        colors='black',
        linewidths=0.3,
        transform=ccrs.PlateCarree()
        )

    ### ### ###
    ### ### ###

    countf_ECMWF = ax_ECMWF.contourf(
        df_lon_2D.values,
        df_lat_2D.values,
        tp3_ECMWF,
        levels=livelli_tp3,
        extend='both',
        cmap=mappa_colori,
        transform=ccrs.PlateCarree()
        )

    count_ECMWF = ax_ECMWF.contour(
        df_lon_2D.values,
        df_lat_2D.values,
        tp3_ECMWF,
        levels=livelli_tp3,
        # extend='both',
        colors='black',
        linewidths=0.3,
        transform=ccrs.PlateCarree()
        )

    ### ### ###
    ### ### ###

    if time_step <= 48:
        tmp_tp3_MOLOCH = np.rot90(tp3_MOLOCH.values[ind_t, ...].T, 1)

        if usa_maschera_radar:
            maschera_MOLOCH = zoom(data_orig, (tmp_tp3_MOLOCH.shape[0] / data_orig.shape[0], tmp_tp3_MOLOCH.shape[1] / data_orig.shape[1]), order=0)
            tmp_tp3_MOLOCH = np.where(maschera_MOLOCH == 1, tmp_tp3_MOLOCH, np.nan)

        countf_MOLOCH = ax_MOLOCH.contourf(
            lon_MOLOCH,
            np.rot90(lat_MOLOCH.T, 1),
            tmp_tp3_MOLOCH,
            levels=livelli_tp3,
            extend='both',
            cmap=mappa_colori,
            transform=ccrs.PlateCarree()
            )

        count_MOLOCH = ax_MOLOCH.contour(
            lon_MOLOCH,
            np.rot90(lat_MOLOCH.T, 1),
            tmp_tp3_MOLOCH,
            levels=livelli_tp3,
            # extend='both',
            colors='black',
            linewidths=0.3,
            transform=ccrs.PlateCarree()
            )

    ### ### ###
    ### ### ###

    countf_radar = ax_radar.contourf(
        sub_lon_2D,
        sub_lat_2D,
        tp3_radar,
        levels=livelli_tp3,
        extend='both',
        cmap=mappa_colori,
        transform=ccrs.PlateCarree()
        )

    count_radar = ax_radar.contour(
        sub_lon_2D,
        sub_lat_2D,
        tp3_radar,
        levels=livelli_tp3,
        # extend='both',
        colors='black',
        linewidths=0.3,
        transform=ccrs.PlateCarree()
        )

    ### ### ###
    ### ### ###

    if time_step <= 48:
        cbar_ax = fig.add_axes([0.2+0.1, 0.05, 0.6-0.2, 0.03]) # x, y, lunghezza, altezza
    else:
        cbar_ax = fig.add_axes([0.15-0.025+0.1, 0.05, 0.6-0.05, 0.03]) # x, y, lunghezza, altezza

    cbar = plt.colorbar(countf_rete, cax=cbar_ax, location='bottom')
    cbar.set_ticks(livelli_tp3)

    ### ### ###
    ### ### ###

    nome_png = f"{str(t).split(' ')[0]}_{str(t).split(' ')[1].replace(':', '_')}"
    plt.savefig(f'{cartella_output_previsione}/tp3_{nome_png}.png', dpi=300, format='png', bbox_inches='tight')

    if config.getboolean('PREVISIONE_3D', 'pop_up_figure'):
        plt.show()
    plt.close()

print('\n\nDone previsione_3D.py')

# %%
### Problemi con la maschera del radar
# tmp_tp3_MOLOCH = np.rot90(tp3_MOLOCH.values[ind_t, ...].T, 1)

# maschera_MOLOCH = zoom(data_orig, (tmp_tp3_MOLOCH.shape[0] / data_orig.shape[0], tmp_tp3_MOLOCH.shape[1] / data_orig.shape[1]), order=0)
# tmp_tp3_MOLOCH = np.where(maschera_MOLOCH == 1, tmp_tp3_MOLOCH, np.nan)

# fig, ax = plt.subplots(1, 1, figsize=(8, 8), subplot_kw={'projection': ccrs.PlateCarree()})

# ax.set_extent(area)
# ax.add_feature(cfeature.BORDERS, lw=0.4)
# ax.add_feature(cfeature.COASTLINE, lw=0.4)
# ax.set_aspect('auto', adjustable=None)

# countf_MOLOCH = ax.contourf(
#     lon_MOLOCH,
#     np.rot90(lat_MOLOCH.T, 1),
#     tmp_tp3_MOLOCH,
#     levels=livelli_tp3,
#     extend='both',
#     cmap=mappa_colori,
#     transform=ccrs.PlateCarree()
#     )

# count_MOLOCH = ax.contour(
#     lon_MOLOCH,
#     np.rot90(lat_MOLOCH.T, 1),
#     tmp_tp3_MOLOCH,
#     levels=livelli_tp3,
#     # extend='both',
#     colors='black',
#     linewidths=0.3,
#     transform=ccrs.PlateCarree()
#     )

# plt.show()
# plt.close()
