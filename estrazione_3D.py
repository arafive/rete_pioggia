"""Script delle estrazioni per il campo 3D (tempo, lon, lat)."""

import os
import pickle
import cfgrib
import configparser

import numpy as np
import pandas as pd

from metpy.units import units
from metpy.calc import relative_humidity_from_mixing_ratio
from metpy.calc import relative_humidity_from_dewpoint
# from metpy.calc import dewpoint_from_relative_humidity
from metpy.calc import potential_temperature
from metpy.calc import wind_direction
from metpy.calc import virtual_temperature

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/test/rete_pioggia',
    '/run/media/daniele.carnevale/Daniele2TB/test/rete_pioggia'
]

os.chdir([x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0])
del (lista_possibili_cartelle_lavoro)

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
from funzioni import f_round

#%%
print(r"""
           _                 _                             ____  _____
          | |               (_)                           |___ \|  __ \
  ___  ___| |_ _ __ __ _ _____  ___  _ __   ___             __) | |  | |      _ __  _   _
 / _ \/ __| __| '__/ _` |_  / |/ _ \| '_ \ / _ \           |__ <| |  | |     | '_ \| | | |
|  __/\__ \ |_| | | (_| |/ /| | (_) | | | |  __/           ___) | |__| |  _  | |_) | |_| |
 \___||___/\__|_|  \__,_/___|_|\___/|_| |_|\___|  ______  |____/|_____/  (_) | .__/ \__, |
                                                 |______|                    | |     __/ |
                                                                             |_|    |___/

""")

logger = f_logger('DEBUG')

logger.info('CARICO IL FILE config.ini DI QUESTO SCRIPT DI ESTRAZIONE_3D')

config = configparser.ConfigParser()
config.read('./config.ini')

### Devo ridefinirlo adesso che ho importato il config altrimenti non potrei usare i primi messaggi di info e debug sopra
logger = f_logger(config.get('COMMON', 'livello_minimo_logging'))

inizio_run = pd.to_datetime(config.get('ESTRAZIONE_3D', 'inizio_run'))
# modello = config.get('ESTRAZIONE_3D', 'modello')
modello = 'ECMWF'

cartella_output_estrazione = f_crea_cartella(f'./estrazione_3D/{modello}/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}/{inizio_run.hour:02d}')
os.makedirs(f'{cartella_output_estrazione}/estrazioni', exist_ok=True)
f_copia_script_originali(['./config.ini', './estrazione_3D.py', './funzioni.py'], cartella_output_estrazione)

dict_param_grib = {
    'ECMWF': {
        'percorso': f'{cartella_modelli}/ECMWF/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}',
        'nome': f'ecmf_0.1_{inizio_run.year}{inizio_run.month:02d}{inizio_run.day:02d}{inizio_run.hour:02d}_181x161_2_20_34_50_undef_undef.grb',
        'variabili_da_estrarre': ['cape', 'cp', 'd2m', 'gh', 'hcc', 'lcc', 'mcc', 'msl', 'pt', 'q', 'skt', 'sp', 't', 't2m', 'tcc', 'tcw', 'tp', 'u', 'u10', 'v', 'v10', 'w', 'z']
    },

    'BOLAM': {
        'percorso': f'{cartella_modelli}/BOLAM/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}',
        'nome': f'bo08_{inizio_run.year}{inizio_run.month:02d}{inizio_run.day:02d}{inizio_run.day:02d}.grib2',
        'variabili_da_estrarre': ['cp3', 'tp3', 'cape_con', 'clct', 'gh', 'hcc', 'lapr', 'lcc', 'mcc', 'pmsl', 'pv', 'qv', 'r2', 't', 't2m', 'u', 'u10', 'v', 'v10', 'w']
    },

    'MOLOCH': {
        'percorso': f'{cartella_modelli}/BOLAM/{inizio_run.year}/{inizio_run.month:02d}/{inizio_run.day:02d}', # In realtà non è sempre vero
        'nome': f'molita15_{inizio_run.year}{inizio_run.month:02d}{inizio_run.day:02d}{inizio_run.day:02d}.grib2',
        'variabili_da_estrarre': ['u10', 'v10', 't2m', 'r2', 't', 'u', 'v', 'gh', 'qv', 'pmsl', 'blh', 'lapr', 'lcc', 'mcc', 'hcc', 'gust', 'clct', 'cape_con', 'tp3']
    }
}

livelli_da_estrarre = [900, 850, 700, 500, 250]

# %%

lista_ds = cfgrib.open_datasets(
    f"{dict_param_grib[modello]['percorso']}/{dict_param_grib[modello]['nome']}",
    backend_kwargs={'indexpath': f"/tmp/{dict_param_grib[modello]['nome']}_lista_ds.idx"}
    )

df_attrs = f_dataframe_ds_variabili(lista_ds)

lon_2D, lat_2D = np.meshgrid(lista_ds[0]['longitude'], lista_ds[0]['latitude'])

indici_2D = np.empty(lon_2D.shape, dtype=object)
for i in range(indici_2D.shape[0]):
    for j in range(indici_2D.shape[1]):
        indici_2D[i, j] = (i, j)

del (i, j)

lista_indici = list(indici_2D.reshape(indici_2D.shape[0] * indici_2D.shape[1]))

#######################
#######################

for coppia in lista_indici:
    lon = lon_2D[coppia]
    lat = lat_2D[coppia]

    ### Solo area LILAM
    if (lon >= 4.0 and lon <= 12.82) and (lat >= 42.05 and lat <= 47.95):
        pass
    else:
        logger.debug(f'lon: {lon} e lat: {lat} sono fuori dalla zona. Continuo')
        continue

    if os.path.exists(f'{cartella_output_estrazione}/estrazioni/df_feature_coppia_{coppia[0]}_{coppia[1]}.csv'):
        continue

    f_log_ciclo_for([[f'{modello} · {str(inizio_run)} · Coppia indici [lon: {round(lon, 2)}, lat: {round(lat, 2)}], ', coppia, lista_indici]])

    df_feature_coppia = pd.DataFrame(index=pd.date_range(inizio_run, periods=1000, freq='1h'))

    for v in dict_param_grib[modello]['variabili_da_estrarre']:
        df_sub_attrs = df_attrs.loc[v, :]

        if type(df_sub_attrs) == pd.core.series.Series:
            df_sub_attrs = df_sub_attrs.to_frame().T

        ### Ciclo sulla posizione degli indici
        for i in range(df_sub_attrs.shape[0]):

            grib_dataType = df_sub_attrs.iloc[i]['GRIB_dataType']
            grib_typeOfLevel = df_sub_attrs.iloc[i]['GRIB_typeOfLevel']

            ds = lista_ds[df_sub_attrs.iloc[i]['id_ds']]

            tempi = pd.to_datetime(ds['valid_time'].values)

            if ds[grib_typeOfLevel].values.shape == ():
                livelli = np.array([ds[grib_typeOfLevel].values])
            else:
                livelli = ds[grib_typeOfLevel].values

            livelli = [int(x) for x in livelli]
            logger.debug(f'livelli: {livelli}, grib_dataType: {grib_dataType}, grib_typeOfLevel: {grib_typeOfLevel}, len(ds[v].values.shape: {len(ds[v].values.shape)}')

            if grib_dataType == 'fc' and grib_typeOfLevel in ['surface', 'potentialVorticity'] and len(ds[v].values.shape) == 3:
                ### (tempi, latitudini, longitudini)
                if grib_typeOfLevel == 'potentialVorticity':
                    df_feature_coppia.loc[tempi, f'{v}2PVU_A_{modello}'] = ds[v].values[:, coppia[0], coppia[1]] # la posizione di coppia[0] e coppia[1] è corretta --> verificata con 2D_TIME di MMM su un punto preciso
                else:
                    if v == 'z':
                        df_feature_coppia.loc[tempi, 'Altitude'] = ds[v].values[:, coppia[0], coppia[1]]
                    else:
                        df_feature_coppia.loc[tempi, f'{v}_A_{modello}'] = ds[v].values[:, coppia[0], coppia[1]]

            elif grib_dataType == 'fc' and grib_typeOfLevel == 'isobaricInhPa' and len(ds[v].values.shape) == 4:
                ### (tempi, livelli, latitudini, longitudini)
                for ind_l, l in enumerate(livelli):
                    if l in livelli_da_estrarre:
                        df_feature_coppia.loc[tempi, f'{v}_A_{l}_{modello}'] = ds[v].values[:, ind_l, coppia[0], coppia[1]].squeeze()

            else:
                logger.error(f'Caso non contemplato: {v}, {grib_dataType}, {grib_typeOfLevel}, {ds[v].values.shape}, {len(ds[v].values.shape)}')
                exit(1)

    df_feature_coppia['Latitude'] = lat
    df_feature_coppia['Longitude'] = lon

    df_feature_coppia['sinh'] = np.sin(2 * np.pi * df_feature_coppia.index.hour / 24.0)
    df_feature_coppia['cosh'] = np.cos(2 * np.pi * df_feature_coppia.index.hour / 24.0)
    df_feature_coppia['sinm'] = np.sin(2 * np.pi * df_feature_coppia.index.month / 12.0)
    df_feature_coppia['cosm'] = np.cos(2 * np.pi * df_feature_coppia.index.month / 12.0)

    #####
    ##### Modulo e direzione del vento
    #####

    lista_colonne_u = [x for x in df_feature_coppia.columns if x.startswith('u_') or x.startswith('u2PVU_')]
    lista_colonne_v = [x for x in df_feature_coppia.columns if x.startswith('v_') or x.startswith('v2PVU_')]

    for col_u, col_v in zip(lista_colonne_u, lista_colonne_v):

        ws = np.sqrt(df_feature_coppia[col_u] ** 2 + df_feature_coppia[col_v] ** 2)
        direz = np.deg2rad(wind_direction(df_feature_coppia[col_u].values * units('m/s'), df_feature_coppia[col_v].values * units('m/s'), convention='from').magnitude)

        df_ws = pd.DataFrame(ws, columns=[f'ws{col_u[1:]}'], index=df_feature_coppia.index)
        df_direz = pd.DataFrame(direz, columns=[f'dir{col_u[1:]}'], index=df_feature_coppia.index)

        df_feature_coppia = pd.concat([df_feature_coppia, df_ws, df_direz], axis=1)

    lista_colonne_u10 = [x for x in df_feature_coppia.columns if x.startswith('u10')]
    lista_colonne_v10 = [x for x in df_feature_coppia.columns if x.startswith('v10')]

    for col_u10, col_v10 in zip(lista_colonne_u10, lista_colonne_v10):
        ws10 = np.sqrt(df_feature_coppia[col_u10] ** 2 + df_feature_coppia[col_v10] ** 2)
        direz10 = np.deg2rad(wind_direction(df_feature_coppia[col_u10].values * units('m/s'), df_feature_coppia[col_v10].values * units('m/s'), convention='from').magnitude)

        df_ws10 = pd.DataFrame(ws10, columns=[col_u10.replace('u10', 'ws10')], index=df_feature_coppia.index)
        df_direz10 = pd.DataFrame(direz10, columns=[col_u10.replace('u10', 'dir10')], index=df_feature_coppia.index)

        df_feature_coppia = pd.concat([df_feature_coppia, df_ws10, df_direz10], axis=1)

    #####
    ##### Umidità relativa
    #####

    lista_colonne_q = [x for x in df_feature_coppia.columns if x.startswith('q_')]
    lista_colonne_t = [x for x in df_feature_coppia.columns if x.startswith('t_')]

    for col_t, col_q in zip(lista_colonne_t, lista_colonne_q):
        livello = int(col_t.split('_')[2])

        df_feature_coppia[col_q] = df_feature_coppia[col_q] * 1000 # Da kg/kg a g/kg
        rh = np.array(relative_humidity_from_mixing_ratio(livello * units.hPa, df_feature_coppia[col_t].values * units.K, df_feature_coppia[col_q].values * units('g/kg')).to('percent'))
        df_rh = pd.DataFrame(rh, columns=[f'rh{col_t[1:]}'], index=df_feature_coppia.index)

        df_feature_coppia = pd.concat([df_feature_coppia, df_rh], axis=1)

    lista_colonne_t2m = [x for x in df_feature_coppia.columns if x.startswith('t2m_')]
    lista_colonne_d2m = [x for x in df_feature_coppia.columns if x.startswith('d2m_')]

    for col_t2m, col_d2m in zip(lista_colonne_t2m, lista_colonne_d2m):
        rh2m = np.array(relative_humidity_from_dewpoint(df_feature_coppia[col_t2m].values * units.K, df_feature_coppia[col_d2m].values * units.K).to('percent'))
        df_rh2m = pd.DataFrame(rh2m, columns=[col_t2m.replace('t2m', 'rh2m')], index=df_feature_coppia.index)

        df_feature_coppia = pd.concat([df_feature_coppia, df_rh2m], axis=1)

    #####
    ##### Temperatura potenziale
    #####

    for col_t in lista_colonne_t:
        livello = int(col_t.split('_')[2])

        theta = np.array(potential_temperature(livello * units.hPa, df_feature_coppia[col_t].values * units.K))
        df_theta = pd.DataFrame(theta, columns=[f'theta{col_t[1:]}'], index=df_feature_coppia.index)

        df_feature_coppia = pd.concat([df_feature_coppia, df_theta], axis=1)

    #####
    ##### Temperatura virtuale
    #####

    for col_t, col_q in zip(lista_colonne_t, lista_colonne_q):
        livello = int(col_t.split('_')[2])

        T_v = np.array(virtual_temperature(df_feature_coppia[col_t].values * units.K, df_feature_coppia[col_q].values * units('g/kg')))
        df_T_v = pd.DataFrame(T_v, columns=[f'Tv{col_t[1:]}'], index=df_feature_coppia.index)

        df_feature_coppia = pd.concat([df_feature_coppia, df_T_v], axis=1)

    #####
    ##### La precipitazione di ECMWF ha bisogno di postprocessing per diventare tp3
    #####

    colonne_tp = [x for x in df_feature_coppia.columns if 'tp' in x or 'cp' in x]

    ### da m a mm
    df_feature_coppia[[x for x in df_feature_coppia if x.startswith('tp')]] = df_feature_coppia[[x for x in df_feature_coppia if x.startswith('tp')]] * 1000
    df_feature_coppia[[x for x in df_feature_coppia if x.startswith('cp')]] = df_feature_coppia[[x for x in df_feature_coppia if x.startswith('cp')]] * 1000

    df_feature_coppia[colonne_tp] = df_feature_coppia[colonne_tp].clip(lower=0) # se è <0, va a 0

    #####
    ##### Cumulate precipitative
    #####

    lista_cumulate = [6, 12, 24]

    df_feature_coppia.index = pd.to_datetime(df_feature_coppia.index)
    df_shift = df_feature_coppia.copy()

    df_shift.index = df_shift.index - pd.Timedelta(seconds=1)
    lista_df_D = list(df_shift.groupby(pd.Grouper(axis=0, freq='D')))

    dict_prec_cumulate = {}

    for cum in lista_cumulate:
        logger.debug(f'cum = {cum}h')
        df_prec_cumulate = pd.DataFrame()

        for d0, df0 in lista_df_D:

            df_tp_cum = pd.DataFrame()
            for col_tp in colonne_tp:

                col_tp_cum = f"{col_tp[0:2]}{cum}_{col_tp.split('_', 1)[-1]}"
                df_tp_cum[col_tp_cum] = df0[col_tp].rolling(f'{cum}h').sum()

            df_prec_cumulate = pd.concat([df_prec_cumulate, df_tp_cum], axis=0)

        dict_prec_cumulate[f'{cum}h'] = df_prec_cumulate

    for valore in dict_prec_cumulate.values():
        valore.index = valore.index + pd.Timedelta(seconds=1)
        df_feature_coppia = pd.concat([df_feature_coppia, valore], axis=1)

    ### Rinomino le tp_* e cp_* in tp3_* e cp3_*
    df_feature_coppia = df_feature_coppia.rename(columns={f'tp_A_{modello}': f'tp3_A_{modello}', f'cp_A_{modello}': f'cp3_A_{modello}'})

    #######################
    #######################

    try:
        df_feature_coppia = df_feature_coppia.astype(float).map(f_round, digits=3)
    except AttributeError:
        df_feature_coppia = df_feature_coppia.astype(float).applymap(f_round, digits=3)

    df_feature_coppia = df_feature_coppia.dropna()

    df_feature_coppia.to_csv(f'{cartella_output_estrazione}/estrazioni/df_feature_coppia_{coppia[0]}_{coppia[1]}.csv', index=True, header=True, na_rep=np.nan, mode='w')

pd.DataFrame(lon_2D).to_csv(f'{cartella_output_estrazione}/df_lon_2D.csv', mode='w')
pd.DataFrame(lat_2D).to_csv(f'{cartella_output_estrazione}/df_lat_2D.csv', mode='w')
pd.DataFrame(indici_2D).to_csv(f'{cartella_output_estrazione}/df_indici_2D.csv', mode='w')

print('\n\nDone estrazione_3D.py')
