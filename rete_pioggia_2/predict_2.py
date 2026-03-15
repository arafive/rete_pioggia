"""Predict."""

import os
import pickle
import warnings
import configparser
import multiprocessing

warnings.filterwarnings(
    "ignore",
    message="The behavior of array concatenation with empty entries is deprecated.*",
    category=FutureWarning,
)

import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import set_random_seed
from tensorflow.config.experimental import enable_op_determinism

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/test/rete_pioggia_2',
    '/run/media/daniele.carnevale/Daniele2TB/test/rete_pioggia_2',
    '/project/meteo/DanieleC/rete_pioggia_2'
    ]

os.chdir([x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0])
del (lista_possibili_cartelle_lavoro)

from funzioni_2 import f_crea_cartella
from funzioni_2 import f_log_ciclo_for
from funzioni_2 import f_copia_script_originali
from funzioni_2 import f_creazione_df_feature
from funzioni_2 import f_predict_stazione
from funzioni_2 import f_perfezionamento_df_feature

def f_calcolo_cumulate_pioggia(sr):
    """Calcolo cumulate pioggia."""
    assert type(sr) == pd.core.series.Series
    
    df_tot = pd.DataFrame()
    
    sr_shift = sr.copy()
    sr_shift.index = sr_shift.index - pd.Timedelta(seconds=1)
    lista_sr_D = list(sr_shift.groupby(pd.Grouper(axis=0, freq='D')))
  
    dict_cum = {}
    
    for cum in [6, 12, 24]:
        # print(f'cum = {cum}h')
        df_cum = pd.DataFrame()
  
        for d0, df0 in lista_sr_D:
            df_cum = pd.concat([df_cum, df0.rolling(f'{cum}h').sum()], axis=0)
            
        dict_cum[f'{cum}h'] = df_cum
        
    for valore in dict_cum.values():
        valore.index = valore.index + pd.Timedelta(seconds=1)
        df_tot = pd.concat([df_tot, valore], axis=1)
    df_tot.columns = [str(x) for x in [6, 12, 24]]
    
    return df_tot

# %%

print('\n=== predict_2.py ===\n')

# ===
# ====== CARICO IL FILE config.ini DI QUESTO SCRIPT DI PREDICT

config_predict = configparser.ConfigParser()
config_predict.read('./config_2.ini')

id_modello_trainato = config_predict.get('PREDICT', 'id_modello_trainato')
cartella_modello_trainato = f'./training/training_{id_modello_trainato}'
cartella_modelli_benchmark = config_predict.get('PREDICT', 'cartella_modelli_benchmark')
print(f'\nCartella del training : {cartella_modello_trainato}\n')

# ===
# ====== CARICO IL FILE config.ini DELLO SCRIPT DEL TRAINING

config = configparser.ConfigParser()
config.read(f'{cartella_modello_trainato}/config_2.ini')

cartella_feature      = config.get('TRAINING-COMMON', 'cartella_feature')
regione               = config.get('TRAINING-COMMON', 'regione')
cumulata_da_prevedere = config.get('TRAINING-COMMON', 'cumulata_da_prevedere')
forecast_lead_time    = config.get('TRAINING-COMMON', 'forecast_lead_time')
colonna_variabile_da_prevedere = config.get('TRAINING-COMMON', 'colonna_variabile_da_prevedere')
ora_start_forecast    = config.get('PREPROCESSING', 'ora_start_forecast')

dict_stazioni_kfoldate = pickle.load(open(f'{cartella_feature}/dict_stazioni_kfoldate.pkl', 'rb'))

set_random_seed(int(config.get('TRAINING-COMMON', 'seed')))
enable_op_determinism()

cartella_output_predict = f_crea_cartella(f'./predict/predict_{id_modello_trainato}')
f_copia_script_originali(['./config_2.ini', './predict_2.py', './funzioni_2.py'], cartella_output_predict)

soglia_pioggia_modelli = 0.2

# %%

print('\nINIZIO DEL CICLO DI PREDICT SUI FOLD\n')

fold_da_ciclare = range(1, int(config.get('TRAINING-COMMON', 'numero_fold')) + 1)

dict_predict = {f'{y}_fold_{x}': {} for y in ['train', 'test'] for x in fold_da_ciclare}

# def f_ciclo_fold(k):
for k in fold_da_ciclare:
    cartella_dati = f'{cartella_modello_trainato}/fold_{k}'

    print('\nCARICO IL CLASSIFICATORE E IL REGRESSORE\n')
    modello_cla = load_model(f'{cartella_dati}/modello_cla.keras')
    modello_reg = load_model(f'{cartella_dati}/modello_reg.keras')

    print('\nCARICO GLI SCALER\n')
    scaler_cla = pickle.load(open(f'{cartella_dati}/scaler_cla.pkl', 'rb'))
    scaler_reg = pickle.load(open(f'{cartella_dati}/scaler_reg.pkl', 'rb'))

    stazioni_train_fold = dict_stazioni_kfoldate[f'train_fold_{k}']
    stazioni_test_fold  = dict_stazioni_kfoldate[f'test_fold_{k}']
    
    df_dove_sono_le_stazioni = pd.concat([pd.DataFrame({'dove': 'train'}, index=stazioni_train_fold), pd.DataFrame({'dove': 'test'}, index=stazioni_test_fold)], axis=0)
    assert len(stazioni_train_fold) > len(stazioni_test_fold)

    stazioni_da_prevedere = sorted(stazioni_train_fold + stazioni_test_fold)

    for s in stazioni_da_prevedere:
        f_log_ciclo_for([['k = ', k, fold_da_ciclare], ['Stazione ', s, stazioni_da_prevedere]])

        ### PREPROCESSING DEL DATAFRAME DELLE FEATURE
        df_feature_stazione, df_indici_stazione = f_creazione_df_feature(f'{cartella_feature}/singole_stazioni', s)
        
        print('\nPERFEZIONAMENTO DEI DATAFRAME DELLE FEATURE CON LE OPZIONI \'tipo_di_dataset\' E \'lista_var_da_non_usare\'\n')
        df_feature_stazione = f_perfezionamento_df_feature(df_feature_stazione, config)
    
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

        ### Rielaboro 'df_previsioni' per aggiungere tutto quello che mi servirà dopo
        df_previsioni = df_previsioni.rename(columns={
            f'{s}_cla_prob': f'{s}_tp{cumulata_da_prevedere}_rete_cla_prob',
            f'{s}_cla_soglia': f'{s}_tp{cumulata_da_prevedere}_rete_cla_soglia',
            f'{s}_reg': f'{s}_tp{cumulata_da_prevedere}_rete_reg',
            f'{s}_cla+soglia_reg': f'{s}_tp{cumulata_da_prevedere}_rete_cla_soglia_reg',
            f'{s}_obs_cla': f'{s}_tp{cumulata_da_prevedere}_cla_obs',
            f'{s}_obs_reg': f'{s}_tp{cumulata_da_prevedere}_reg_obs',
            })
        
        ### Aggiungo le diverse cumulate osservate
        cartella_osservati = f'../Osservazioni_{regione}'
        df_osservati = pd.read_csv(f'{cartella_osservati}/osservati/{s}.csv', index_col=0, parse_dates=True)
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

        ### Aggiungo le previsioni e cumulate degli altri modelli
        for m in ['ECMWF', 'BOLAM', 'MOLOCH']:
            cartella_modelli_benchmark_completa = f"{cartella_modelli_benchmark}/{m}/{ora_start_forecast}/{forecast_lead_time.replace('_', '-')}"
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
            df_tp_cla.columns = [x.replace('_reg', '_cla') for x in df_tp_cla.columns]
            
            df_previsioni = pd.concat([df_previsioni, df_tp_reg, df_tp_cla], axis=1)
        del (m)
            
        df_cum_rete_reg = f_calcolo_cumulate_pioggia(df_previsioni[f'{s}_tp{cumulata_da_prevedere}_rete_reg'])
        df_cum_rete_reg.columns = [f'{s}_tp{x}_rete_reg' for x in df_cum_rete_reg.columns]
            
        df_cum_rete_cla_soglia_reg = f_calcolo_cumulate_pioggia(df_previsioni[f'{s}_tp{cumulata_da_prevedere}_rete_cla_soglia_reg'])
        df_cum_rete_cla_soglia_reg.columns = [f'{s}_tp{x}_rete_cla_soglia_reg' for x in df_cum_rete_reg.columns]

        df_previsioni = pd.concat([df_previsioni, df_cum_rete_reg, df_cum_rete_cla_soglia_reg], axis=1)

        ### Metto un po' di ordine
        df_previsioni = df_previsioni.dropna()
        df_previsioni = df_previsioni.reindex(pd.date_range('2020-01-01', '2024-01-01', freq='3h'), fill_value=np.nan)

        dict_ordine = {}
        for i in ['rete', 'ECMWF', 'BOLAM', 'MOLOCH', 'obs']:
            dict_ordine[i] = df_previsioni[[x for x in df_previsioni.columns if i in x]]
            dict_ordine[i] = dict_ordine[i].reindex(sorted(dict_ordine[i].columns), axis=1)
        del (i)
        
        assert np.array([x.shape[1] for x in dict_ordine.values()]).sum() == df_previsioni.shape[1]
        
        df_previsioni = pd.concat([x for x in dict_ordine.values()], axis=1)
        
        dict_predict[f"{df_dove_sono_le_stazioni.loc[s, 'dove']}_fold_{k}"][s] = df_previsioni
        
    pickle.dump(dict_predict, open(f'{cartella_output_predict}/dict_predict_fold_{k}.pkl', 'wb'))

# # # # # # # #   # # # # # # # #   # # # # # # # #
# # # # # # # #   # # # # # # # #   # # # # # # # #
# # # # # # # #   # # # # # # # #   # # # # # # # #

# if config_predict.getboolean('PREDICT', 'parallellizza_sui_fold'):
#     pool = multiprocessing.Pool(processes=int(config.get('TRAINING-COMMON', 'numero_fold')))
#     pool.map(f_ciclo_fold, fold_da_ciclare)
#     pool.close()
#     pool.join() # Aspetta che tutti finiscano

# else:
#     ### Ciclo sui fold
#     for k in fold_da_ciclare:
#         f_ciclo_fold(k)
        
os.system('paplay ./Positive_daniele.ogg')

print('\n\nDone predict_2.py')
