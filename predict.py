"""Script di predict."""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0 = DEBUG, 1 = INFO, 2 = WARNING, 3 = ERROR
os.environ['TF_XLA_FLAGS'] = '--xla_disable_eager_execution'

import pickle
import configparser
import multiprocessing

import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model
from keras.layers import LeakyReLU

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/test/rete_pioggia',
    '/run/media/daniele.carnevale/Daniele2TB/test/rete_pioggia',
    '/project/meteo/DanieleC/rete_pioggia'
]

os.chdir([x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0])
del (lista_possibili_cartelle_lavoro)

from funzioni import f_logger
from funzioni import f_crea_cartella
from funzioni import f_copia_script_originali
from funzioni import f_log_ciclo_for
from funzioni import f_creazione_df_feature
# from funzioni import f_perfezionamento_df_feature
from funzioni import f_perfezionamento_df_feature_feature_names
from funzioni import f_predict_stazione
from funzioni import SOL

# %%
print(r"""
                     _ _      _
                    | (_)    | |
  _ __  _ __ ___  __| |_  ___| |_       _ __  _   _
 | '_ \| '__/ _ \/ _` | |/ __| __|     | '_ \| | | |
 | |_) | | |  __/ (_| | | (__| |_   _  | |_) | |_| |
 | .__/|_|  \___|\__,_|_|\___|\__| (_) | .__/ \__, |
 | |                                   | |     __/ |
 |_|                                   |_|    |___/

""")

logger = f_logger('DEBUG')

logger.debug('CARICO IL FILE config.ini DI QUESTO SCRIPT DI PREDICT')

config_predict = configparser.ConfigParser()
config_predict.read('./config.ini')

### Devo ridefinirlo adesso che ho importato il config altrimenti non potrei usare i primi messaggi di info e debug sopra
logger = f_logger(config_predict.get('COMMON', 'livello_minimo_logging'))

id_modello_trainato = config_predict.get('PREDICT', 'id_modello_trainato')
cartella_modello_trainato = f'training/training_{id_modello_trainato}'

logger.debug('CARICO IL FILE config.ini DELLO SCRIPT DEL TRAINING')

config = configparser.ConfigParser()
config.read(f'./{cartella_modello_trainato}/config.ini')

cartella_modelli_benchmark = config.get('PREDICT', 'cartella_modelli_benchmark')
soglia_pioggia_modelli     = float(config.get('PREDICT', 'soglia_pioggia_modelli'))

cartella_feature      = config.get('TRAINING-COMMON', 'cartella_feature')
regione               = 'Liguria'
cumulata_da_prevedere = '3h'
forecast_lead_time    = cartella_feature.split('/')[3]
colonna_variabile_da_prevedere = 'Precipitazione [mm/3h]'
ora_start_forecast    = '00'

dict_stazioni_kfoldate = pickle.load(open(f'{cartella_feature}/dict_stazioni_kfoldate.pkl', 'rb'))

### ??? Non credo servano
# set_random_seed(int(config.get('TRAINING-COMMON', 'seed')))
# enable_op_determinism()

cartella_output_predict = f_crea_cartella(f'./predict/predict_{id_modello_trainato}')
f_copia_script_originali(['./config.ini', './predict.py', './funzioni.py'], cartella_output_predict)

# %%

logger.info('INIZIO DEL CICLO DI PREDICT SUI FOLD')

fold_da_ciclare  = range(1, int(cartella_feature.split('k_')[1][0]) + 1)

dict_predict = {f'{y}_fold_{x}': {} for y in ['train', 'test'] for x in fold_da_ciclare}

def f_ciclo_fold(k):
# for k in fold_da_ciclare:
    cartella_dati = f'{cartella_modello_trainato}/fold_{k}'

    logger.info('CARICO IL CLASSIFICATORE E IL REGRESSORE')
    modello_cla = load_model(f'{cartella_dati}/modello_cla.keras', custom_objects={'LeakyReLU': LeakyReLU, 'SOL_': SOL})
    modello_reg = load_model(f'{cartella_dati}/modello_reg.keras', custom_objects={'LeakyReLU': LeakyReLU})

    logger.info('CARICO GLI SCALER')
    scaler_cla = pickle.load(open(f'{cartella_dati}/scaler_cla.pkl', 'rb'))
    scaler_reg = pickle.load(open(f'{cartella_dati}/scaler_reg.pkl', 'rb'))

    stazioni_train_fold = dict_stazioni_kfoldate[f'train_fold_{k}']
    stazioni_test_fold  = dict_stazioni_kfoldate[f'test_fold_{k}']

    df_dove_sono_le_stazioni = pd.concat([pd.DataFrame({'dove': 'train'}, index=stazioni_train_fold), pd.DataFrame({'dove': 'test'}, index=stazioni_test_fold)], axis=0)
    assert len(stazioni_train_fold) > len(stazioni_test_fold), 'Stazioni di test maggiori delle stazioni di training.'

    stazioni_da_prevedere = sorted(stazioni_train_fold + stazioni_test_fold)

    for s in stazioni_da_prevedere:
        f_log_ciclo_for([['k = ', k, fold_da_ciclare], ['Stazione ', s, stazioni_da_prevedere]])

        logger.info('PREPROCESSING DEL DATAFRAME DELLE FEATURE')
        df_feature_stazione, df_indici_stazione = f_creazione_df_feature(f'{cartella_feature}/singole_stazioni', s)

        ### Commento perché l'altro modo con 'feature_names_in_' è più pulito e sicuro
        ### --------------------
        # logger.info('PERFEZIONAMENTO DEI DATAFRAME DELLE FEATURE CON LE OPZIONI E \'lista_var_da_non_usare\'')
        # df_feature_stazione = f_perfezionamento_df_feature(df_feature_stazione, config)
        ### --------------------

        df_feature_stazione = f_perfezionamento_df_feature_feature_names(s, df_feature_stazione, scaler_cla, colonna_variabile_da_prevedere)

        df_previsioni = f_predict_stazione(cartella_dati,
                                           cartella_modello_trainato,
                                           s,
                                           k,
                                           df_feature_stazione,
                                           df_indici_stazione,
                                           config,
                                           modello_cla,
                                           modello_reg,
                                           scaler_cla,
                                           scaler_reg)

        logger.debug("Rielaboro 'df_previsioni' per aggiungere tutto quello che mi servirà dopo")

        ora_cum_da_prevedere = cumulata_da_prevedere[0]
        df_previsioni = df_previsioni.rename(columns={
            f'{s}_cla_prob': f'{s}_tp{ora_cum_da_prevedere}_rete_cla_prob',
            f'{s}_cla_soglia': f'{s}_tp{ora_cum_da_prevedere}_rete_cla_soglia',
            f'{s}_reg': f'{s}_tp{ora_cum_da_prevedere}_rete_reg',
            f'{s}_cla+soglia_reg': f'{s}_tp{ora_cum_da_prevedere}_rete_cla_soglia_reg',
            f'{s}_obs_cla': f'{s}_tp{ora_cum_da_prevedere}_cla_obs',
            f'{s}_obs_reg': f'{s}_tp{ora_cum_da_prevedere}_reg_obs',
            })

        logger.debug('Aggiungo le diverse cumulate osservate')
        cartella_osservati = config_predict.get('PREPROCESSING', 'cartella_osservati')
        df_osservati = pd.read_csv(f'{cartella_osservati}/{s}.csv', index_col=0, parse_dates=True)
        df_osservati_reg = df_osservati[['Precipitazione [mm/6h]', 'Precipitazione [mm/12h]', 'Precipitazione [mm/24h]']]

        df_osservati_reg = df_osservati_reg.rename(columns={
            'Precipitazione [mm/6h]': f'{s}_tp6_reg_obs',
            'Precipitazione [mm/12h]': f'{s}_tp12_reg_obs',
            'Precipitazione [mm/24h]': f'{s}_tp24_reg_obs',
            })

        try:
            df_osservati_cla = df_osservati_reg.map(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
        except AttributeError:
            df_osservati_cla = df_osservati_reg.applymap(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)

        df_osservati_cla.columns = [x.replace('_reg', '_cla') for x in df_osservati_cla.columns]

        df_previsioni = pd.concat([df_previsioni, df_osservati_reg, df_osservati_cla], axis=1)

        logger.debug('Aggiungo le previsioni e cumulate degli altri modelli')

        ### C'è un problema: se il training è stato fatto con i dati a 48-72, ovviamente non c'è il MOLOCH
        lista_modelli = ['ECMWF', 'BOLAM', 'MOLOCH'] if not '72' in cartella_feature else ['ECMWF', 'BOLAM']
        for m in lista_modelli:
            cartella_modelli_benchmark_completa = f"{cartella_modelli_benchmark}/{m}/{ora_start_forecast}/{forecast_lead_time.replace('_', '-')}/dataset_tutti_i_punti"
            nome_df_m = f"df_{forecast_lead_time.replace('_', '-')}_{s}_{m}_{regione}.csv"
            df_m = pd.read_csv(f'{cartella_modelli_benchmark_completa}/{nome_df_m}', index_col=0, parse_dates=True)

            df_tp_reg = df_m[[x for x in df_m.columns if x.startswith('tp') and '_A_' in x]]
            df_tp_reg = df_tp_reg.rename(columns={
                f'tp3_A_{s}': f'{s}_tp3_{m}_reg',
                f'tp6_A_{s}': f'{s}_tp6_{m}_reg',
                f'tp12_A_{s}': f'{s}_tp12_{m}_reg',
                f'tp24_A_{s}': f'{s}_tp24_{m}_reg',
                })

            try:
                df_tp_cla = df_tp_reg.map(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
            except AttributeError:
                df_tp_cla = df_tp_reg.applymap(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)

            df_tp_cla.columns = [x.replace('_reg', '_cla') for x in df_tp_reg.columns]

            df_previsioni = pd.concat([df_previsioni, df_tp_reg, df_tp_cla], axis=1)

        df_previsioni = df_previsioni.dropna()
        df_previsioni = df_previsioni.reindex(pd.date_range('2020-01-01', '2025-01-01', freq='3h'), fill_value=np.nan)

        logger.debug('Calcolo le cumulate superiori per la previsione della rete')

        def f_calcolo_cumulate_pioggia(sr):
            """Calcolo cumulate pioggia."""
            assert type(sr) == pd.core.series.Series

            import warnings
            warnings.simplefilter(action='ignore', category=FutureWarning)

            df_tot = pd.DataFrame()

            sr_shift = sr.copy()
            sr_shift.index = sr_shift.index - pd.Timedelta(seconds=1)
            lista_sr_D = list(sr_shift.groupby(pd.Grouper(axis=0, freq='D')))

            dict_cum = {}

            for cum in [6, 12, 24]:
                logger.debug(f'cum = {cum}h')
                df_cum = pd.DataFrame()

                for d0, df0 in lista_sr_D:
                    df_cum = pd.concat([df_cum, df0.rolling(f'{cum}h').sum()], axis=0)

                dict_cum[f'{cum}h'] = df_cum

            for valore in dict_cum.values():
                valore.index = valore.index + pd.Timedelta(seconds=1)
                df_tot = pd.concat([df_tot, valore], axis=1)
            df_tot.columns = [str(x) for x in [6, 12, 24]]

            return df_tot

        df_cum_rete_reg = f_calcolo_cumulate_pioggia(df_previsioni[f'{s}_tp{ora_cum_da_prevedere}_rete_reg'])
        df_cum_rete_cla_soglia_reg = f_calcolo_cumulate_pioggia(df_previsioni[f'{s}_tp{ora_cum_da_prevedere}_rete_cla_soglia_reg'])

        try:
            df_cum_rete_cla = df_cum_rete_reg.map(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
            df_cum_rete_cla_soglia_cla = df_cum_rete_cla_soglia_reg.map(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
        except AttributeError:
            df_cum_rete_cla = df_cum_rete_reg.applymap(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
            df_cum_rete_cla_soglia_cla = df_cum_rete_cla_soglia_reg.applymap(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)

        df_cum_rete_cla.columns = [f'{s}_tp{x}_rete_cla' for x in df_cum_rete_cla.columns]
        df_cum_rete_reg.columns = [f'{s}_tp{x}_rete_reg' for x in df_cum_rete_reg.columns]
        df_cum_rete_cla_soglia_cla.columns = [f'{s}_tp{x}_rete_cla_soglia_cla' for x in df_cum_rete_cla_soglia_cla.columns]
        df_cum_rete_cla_soglia_reg.columns = [f'{s}_tp{x}_rete_cla_soglia_reg' for x in df_cum_rete_cla_soglia_reg.columns]

        df_previsioni = pd.concat([df_previsioni, df_cum_rete_reg, df_cum_rete_cla, df_cum_rete_cla_soglia_reg, df_cum_rete_cla_soglia_cla], axis=1)

        logger.debug(f"Aggiungo '{s}_tp3_rete_cla' e '{s}_tp3_rete_cla_soglia_cla'")
        try:
            df_previsioni[f'{s}_tp{ora_cum_da_prevedere}_rete_cla'] = df_previsioni[f'{s}_tp{ora_cum_da_prevedere}_rete_reg'].map(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
            df_previsioni[f'{s}_tp{ora_cum_da_prevedere}_rete_cla_soglia_cla'] = df_previsioni[f'{s}_tp{ora_cum_da_prevedere}_rete_cla_soglia_reg'].map(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
        except AttributeError:
            df_previsioni[f'{s}_tp{ora_cum_da_prevedere}_rete_cla'] = df_previsioni[f'{s}_tp{ora_cum_da_prevedere}_rete_reg'].applymap(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
            df_previsioni[f'{s}_tp{ora_cum_da_prevedere}_rete_cla_soglia_cla'] = df_previsioni[f'{s}_tp{ora_cum_da_prevedere}_rete_cla_soglia_reg'].applymap(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)

        logger.debug('Riordino le colonne')
        df_previsioni = df_previsioni[[
            f'{s}_tp{ora_cum_da_prevedere}_rete_cla_prob',
            f'{s}_tp{ora_cum_da_prevedere}_rete_cla_soglia',

            f'{s}_tp{ora_cum_da_prevedere}_rete_cla',
            f'{s}_tp{ora_cum_da_prevedere}_rete_reg',
            f'{s}_tp6_rete_cla',
            f'{s}_tp6_rete_reg',
            f'{s}_tp12_rete_cla',
            f'{s}_tp12_rete_reg',
            f'{s}_tp24_rete_cla',
            f'{s}_tp24_rete_reg',

            f'{s}_tp{ora_cum_da_prevedere}_rete_cla_soglia_cla',
            f'{s}_tp{ora_cum_da_prevedere}_rete_cla_soglia_reg',
            f'{s}_tp6_rete_cla_soglia_cla',
            f'{s}_tp6_rete_cla_soglia_reg',
            f'{s}_tp12_rete_cla_soglia_cla',
            f'{s}_tp12_rete_cla_soglia_reg',
            f'{s}_tp24_rete_cla_soglia_cla',
            f'{s}_tp24_rete_cla_soglia_reg',

            f'{s}_tp{ora_cum_da_prevedere}_cla_obs',
            f'{s}_tp{ora_cum_da_prevedere}_reg_obs',
            f'{s}_tp6_cla_obs',
            f'{s}_tp6_reg_obs',
            f'{s}_tp12_cla_obs',
            f'{s}_tp12_reg_obs',
            f'{s}_tp24_cla_obs',
            f'{s}_tp24_reg_obs',

            f'{s}_tp3_ECMWF_cla',
            f'{s}_tp3_ECMWF_reg',
            f'{s}_tp6_ECMWF_cla',
            f'{s}_tp6_ECMWF_reg',
            f'{s}_tp12_ECMWF_cla',
            f'{s}_tp12_ECMWF_reg',
            f'{s}_tp24_ECMWF_cla',
            f'{s}_tp24_ECMWF_reg',

            f'{s}_tp3_BOLAM_cla',
            f'{s}_tp3_BOLAM_reg',
            f'{s}_tp6_BOLAM_cla',
            f'{s}_tp6_BOLAM_reg',
            f'{s}_tp12_BOLAM_cla',
            f'{s}_tp12_BOLAM_reg',
            f'{s}_tp24_BOLAM_cla',
            f'{s}_tp24_BOLAM_reg',

            f'{s}_tp3_MOLOCH_cla',
            f'{s}_tp3_MOLOCH_reg',
            f'{s}_tp6_MOLOCH_cla',
            f'{s}_tp6_MOLOCH_reg',
            f'{s}_tp12_MOLOCH_cla',
            f'{s}_tp12_MOLOCH_reg',
            f'{s}_tp24_MOLOCH_cla',
            f'{s}_tp24_MOLOCH_reg'
            ]]

        df_previsioni = df_previsioni.dropna()
        df_previsioni = df_previsioni.reindex(pd.date_range('2020-01-01', '2025-01-01', freq='3h'), fill_value=np.nan)

        ### Commento perché non credo serva più
        ### --------------------
        # dict_ordine = {}
        # for i in ['rete', 'ECMWF', 'BOLAM', 'MOLOCH', 'obs']:
        #     dict_ordine[i] = df_previsioni[[x for x in df_previsioni.columns if i in x]]
        #     dict_ordine[i] = dict_ordine[i].reindex(sorted(dict_ordine[i].columns), axis=1)
        # del (i)

        # assert np.array([x.shape[1] for x in dict_ordine.values()]).sum() == df_previsioni.shape[1]

        # df_previsioni = pd.concat([x for x in dict_ordine.values()], axis=1)
        ### --------------------

        dict_predict[f"{df_dove_sono_le_stazioni.loc[s, 'dove']}_fold_{k}"][s] = df_previsioni

    pickle.dump(dict_predict, open(f'{cartella_output_predict}/dict_predict_fold_{k}.pkl', 'wb'))

# # # # # # # #   # # # # # # # #   # # # # # # # #
# # # # # # # #   # # # # # # # #   # # # # # # # #
# # # # # # # #   # # # # # # # #   # # # # # # # #


if config_predict.getboolean('PREDICT', 'parallellizza_sui_fold'):
    pool = multiprocessing.Pool(processes=int(config.get('TRAINING-COMMON', 'numero_fold')))
    pool.map(f_ciclo_fold, fold_da_ciclare)
    pool.close()
    pool.join() # Aspetta che tutti finiscano

else:
    ### Ciclo sui fold
    for k in fold_da_ciclare:
        f_ciclo_fold(k)

print(f'\n\nDone predict.py {id_modello_trainato}')
