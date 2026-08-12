"""Script di preprocessing."""

import os
import ast
import pickle
import configparser

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/repo/rete_pioggia',
    '/run/media/daniele.carnevale/Daniele2TB/repo/rete_pioggia',
    '/project/meteo/DanieleC/rete_pioggia'
]

os.chdir([x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0])
del (lista_possibili_cartelle_lavoro)

from funzioni import f_logger
from funzioni import f_crea_cartella
from funzioni import f_log_ciclo_for
from funzioni import f_copia_script_originali

# %%
print(r"""
                                                   _
                                                  (_)
  _ __  _ __ ___ _ __  _ __ ___   ___ ___  ___ ___ _ _ __   __ _       _ __  _   _
 | '_ \| '__/ _ \ '_ \| '__/ _ \ / __/ _ \/ __/ __| | '_ \ / _` |     | '_ \| | | |
 | |_) | | |  __/ |_) | | | (_) | (_|  __/\__ \__ \ | | | | (_| |  _  | |_) | |_| |
 | .__/|_|  \___| .__/|_|  \___/ \___\___||___/___/_|_| |_|\__, | (_) | .__/ \__, |
 | |            | |                                         __/ |     | |     __/ |
 |_|            |_|                                        |___/      |_|    |___/

""")

logger = f_logger('INFO')

logger.debug('CARICO IL FILE config.ini DI QUESTO SCRIPT DI PREPROCESSING')

config = configparser.ConfigParser()
config.read('./config.ini')

variabili_comuni_suolo = ast.literal_eval(config.get('PREPROCESSING', 'variabili_comuni_suolo'))
variabili_comuni_quota = ast.literal_eval(config.get('PREPROCESSING', 'variabili_comuni_quota'))
livelli                = ast.literal_eval(config.get('PREPROCESSING', 'livelli'))
variabili_tempo        = ['cosh', 'cosm']
variabili_geo          = ['Latitude', 'Longitude', 'Altitude']

modelli = ast.literal_eval(config.get('PREPROCESSING', 'modelli'))
dict_variabili_modelli = {x: {} for x in modelli}

for m in modelli:
    dict_m = ast.literal_eval(config.get('PREPROCESSING', 'dict_variabili_modelli'))[m]
    dict_variabili_modelli[m]['variabili_suolo'] = dict_m['variabili_suolo'] + variabili_comuni_suolo
    dict_variabili_modelli[m]['variabili_quota'] = dict_m['variabili_quota'] + variabili_comuni_quota
    dict_variabili_modelli[m]['livelli'] = dict_m['livelli'] + livelli

colonna_variabile_da_prevedere = 'Precipitazione [mm/3h]'

fold_da_ciclare       = list(np.arange(1, int(config.get('PREPROCESSING', 'numero_fold')) + 1))
usa_pioggia_modelli   = config.getboolean('PREPROCESSING', 'usa_pioggia_modelli')
tipo_di_dati_estratti_grezzi = config.get('PREPROCESSING', 'tipo_di_dati_estratti_grezzi')

cartella_output_preprocessing                  = f_crea_cartella(f"{config.get('PREPROCESSING', 'cartella_output_preprocessing')}/{'_'.join(modelli)}/feature_pioggia_{str(usa_pioggia_modelli)}")
cartella_output_preprocessing_singole_stazioni = f_crea_cartella(f'{cartella_output_preprocessing}/singole_stazioni')

f_copia_script_originali(['./config.ini', './preprocessing.py', './funzioni.py'], cartella_output_preprocessing)

logger.debug('PRENDO LE INFORMAZIONI GEOGRAFICHE DELLE STAZIONI')

df_coordinate = pd.read_csv(f"{config.get('PREPROCESSING', 'cartella_coordinate')}/df_coordinate_estrazioni_Liguria.csv", index_col=0)
stazioni      = df_coordinate[df_coordinate['is_precipitazione'] == True].index.tolist()

logger.debug('CREO UN\'ISTANZA PER CREARE IL FOLD SULLE STAZIONI')

istanza_kfold            = KFold(int(config.get('PREPROCESSING', 'numero_fold')), random_state=int(config.get('COMMON', 'seed')), shuffle=True)
indici_stazioni_kfoldate = list(istanza_kfold.split(stazioni))

logger.debug('CONSERVO LE STAZIONI K-FOLDATE IN UN DIZIONARIO')

dict_stazioni_kfoldate = {f'{y}_fold_{x}': None for y in ['train', 'test'] for x in range(1, int(config.get('PREPROCESSING', 'numero_fold')) + 1)}

for k in fold_da_ciclare:
    dict_stazioni_kfoldate[f'train_fold_{k}'] = [stazioni[x] for x in indici_stazioni_kfoldate[k - 1][0]]
    dict_stazioni_kfoldate[f'test_fold_{k}']  = [stazioni[x] for x in indici_stazioni_kfoldate[k - 1][1]]

del (k)

# %%
logger.info('PREPARO E SALVO I DATASET DELLE SINGOLE STAZIONI')

for s in stazioni:
    df_singola_stazione = pd.DataFrame()

    for m in modelli:
        f_log_ciclo_for([['Stazione ', s, stazioni], ['Modello ', m, modelli]])

        flt = config.get('PREPROCESSING', 'forecast_lead_time').replace('_', '-')
        percorso_file = f"{config.get('PREPROCESSING', 'cartella_dati_estratti_grezzi')}/{m}/00/{flt}/dataset_{tipo_di_dati_estratti_grezzi}/df_{flt}_{s}_{m}_Liguria.csv"
        logger.debug(percorso_file)

        variabili_suolo = dict_variabili_modelli[m]['variabili_suolo']
        variabili_quota = dict_variabili_modelli[m]['variabili_quota']
        livelli         = dict_variabili_modelli[m]['livelli']

        df_stazione_originale = pd.read_csv(percorso_file, index_col=0, parse_dates=True)

        df_feature_suolo = df_stazione_originale[[x for x in df_stazione_originale.columns if f"{x.split('_')[0]}_" in variabili_suolo]]

        df_feature_quota = df_stazione_originale[[x for x in df_stazione_originale.columns if f"{x.split('_')[0]}_" in variabili_quota]]
        df_feature_quota = df_feature_quota[[x for x in df_feature_quota.columns if int(x.split('_')[2]) in livelli]]

        if usa_pioggia_modelli:
            df_pioggia = df_stazione_originale[[x for x in df_stazione_originale.columns if x[0:2] in ['tp', 'cp']]]

            df_modello = pd.concat([df_feature_suolo, df_feature_quota, df_pioggia], axis=1)

        else:
            df_modello = pd.concat([df_feature_suolo, df_feature_quota], axis=1)

        df_modello.columns = [f'{x}_{m}' for x in df_modello.columns]

        df_singola_stazione = pd.concat([df_singola_stazione, df_modello], axis=1)

    if 'sinh' in variabili_tempo:
        df_singola_stazione['sinh'] = np.sin(2 * np.pi * df_singola_stazione.index.hour / 24.0)

    if 'cosh' in variabili_tempo:
        df_singola_stazione['cosh'] = np.cos(2 * np.pi * df_singola_stazione.index.hour / 24.0)

    if 'sinm' in variabili_tempo:
        df_singola_stazione['sinm'] = np.sin(2 * np.pi * df_singola_stazione.index.month / 12.0)

    if 'cosm' in variabili_tempo:
        df_singola_stazione['cosm'] = np.cos(2 * np.pi * df_singola_stazione.index.month / 12.0)

    if 'Latitude' in variabili_geo:
        df_singola_stazione['Latitude'] = df_coordinate.loc[s, 'Latitude']

    if 'Longitude' in variabili_geo:
        df_singola_stazione['Longitude'] = df_coordinate.loc[s, 'Longitude']

    if 'Altitude' in variabili_geo:
        df_singola_stazione['Altitude'] = df_coordinate.loc[s, 'Altitude']

    df_osservato = pd.read_csv(f"{config.get('PREPROCESSING', 'cartella_osservati')}/{s}.csv", index_col=0, parse_dates=True)[colonna_variabile_da_prevedere]
    df_singola_stazione = pd.concat([df_singola_stazione, df_osservato], axis=1)
    df_singola_stazione = df_singola_stazione.dropna()

    df_singola_stazione.to_pickle(f'{cartella_output_preprocessing_singole_stazioni}/{s}.pkl')

del (s, m, flt)

# # # # # #
# # # # # #
# # # # # #

print('\n')
logger.info('INIZIO IL CICLO DI ASSEMBLAMENTO')

for k in fold_da_ciclare:
    df_tot_train = pd.DataFrame()

    for s in dict_stazioni_kfoldate[f'train_fold_{k}']:
        f_log_ciclo_for([['k = ', k, fold_da_ciclare], ['Stazione ', s, dict_stazioni_kfoldate[f'train_fold_{k}']]])

        df_singola_stazione = pickle.load(open(f'{cartella_output_preprocessing_singole_stazioni}/{s}.pkl', 'rb'))
        anni_di_train = sorted([int(x) for x in config.get('PREPROCESSING', 'anni_di_train').split('_')])
        # anni_di_train.remove(int(config.get('PREPROCESSING', 'anno_di_test')))

        df_train = df_singola_stazione.loc[[x for x in df_singola_stazione.index if x.year in anni_di_train]]

        logger.debug('TOLGO IL NOME DELLA STAZIONE DALLE COLONNE DI df_train ALTRIMENTI NON RIESCO A METTERLE TUTTE UNA SOTTO L\'ALTRA')
        df_train.columns = [x.replace(f'_{s}', '') for x in df_train.columns]
        df_tot_train     = pd.concat([df_tot_train, df_train], axis=0)

    df_tot_train.to_pickle(f'{cartella_output_preprocessing}/train_k_{k}.pkl')

with open(f'{cartella_output_preprocessing}/dict_stazioni_kfoldate.pkl', 'wb') as f:
    pickle.dump(dict_stazioni_kfoldate, f)

print('\n\nDone preprocessing.py')
