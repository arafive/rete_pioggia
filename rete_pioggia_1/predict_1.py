
import os
import ast
import copy
import pickle
import configparser

import numpy as np
import pandas as pd

from tensorflow.keras.utils import set_random_seed
from tensorflow.config.experimental import enable_op_determinism
from tensorflow.keras.models import load_model

cartella_repository = os.path.dirname(os.path.realpath('__file__')) # su Spyder funziona ma solo perchè ho impostato a mano la working directory
os.chdir(cartella_repository)

from funzioni import f_log_ciclo_for
from funzioni import f_crea_cartella
from funzioni import f_copia_script_originali
from funzioni import f_ricalibrazione_Caplin
from funzioni import f_creazione_df_feature
from funzioni import f_creazione_df_osservati
from funzioni import f_modello_rete
from funzioni import f_predict_stazione
from funzioni import SOL

# %%

print('\n=== predict.py ===\n')

# ===
# ====== CARICO IL FILE config.ini DI QUESTO SCRIPT DI PREDICT (L'unica cosa che interessa al predict e qual'è la cartella del training)

config = configparser.ConfigParser()
config.read('./config.ini')

cartella_dati_modelli_trainati = config.get('PREDICT', 'cartella_dati_modelli_trainati')
modelli_benchmark              = ast.literal_eval(config.get('PLOTS', 'modelli_benchmark'))
print(f'\nCartella dei modelli trainati : {cartella_dati_modelli_trainati}\n')
ID_training = cartella_dati_modelli_trainati.split('_')[-1]
del (config)

# ===
# ====== CARICO IL FILE config.ini DELLO SCRIPT DEL TRAINING

config_training = configparser.ConfigParser()
config_training.read(f'{cartella_dati_modelli_trainati}/config.ini')

cartella_dati_processati_per_il_training = config_training.get('TRAINING', 'cartella_dati_processati_per_il_training')
regione                                  = cartella_dati_processati_per_il_training.split('/')[2]
forecast_lead_time                       = cartella_dati_processati_per_il_training.split('/')[3]
cumulata_da_prevedere                    = int(cartella_dati_processati_per_il_training.split('/')[4][0])
numero_fold                              = int(cartella_dati_processati_per_il_training.split('/')[5].split('_')[-1])
# anno_test                                = int(cartella_dati_processati_per_il_training.split('/')[6].split('_')[-1])
modelli_da_usare                         = cartella_dati_processati_per_il_training.split('/')[7].split('_')

dict_stazioni_kfoldate                   = pickle.load(open(f'{cartella_dati_processati_per_il_training}/dict_stazioni_kfoldate.pkl', 'rb'))

set_random_seed(int(config_training.get('COMMON', 'seed')))
enable_op_determinism()

cartella_output_predict = f_crea_cartella(f"./predict/predict_{ID_training}")
f_copia_script_originali(['./config.ini', './predict.py', './funzioni.py'], cartella_output_predict)

# %%
#  ██████  ██  ██████ ████████     ██████  ██████  ███████ ██    ██ ██ ███████ ██  ██████  ███    ██ ██ 
#  ██   ██ ██ ██         ██        ██   ██ ██   ██ ██      ██    ██ ██ ██      ██ ██    ██ ████   ██ ██ 
#  ██   ██ ██ ██         ██        ██████  ██████  █████   ██    ██ ██ ███████ ██ ██    ██ ██ ██  ██ ██ 
#  ██   ██ ██ ██         ██        ██      ██   ██ ██       ██  ██  ██      ██ ██ ██    ██ ██  ██ ██ ██ 
#  ██████  ██  ██████    ██        ██      ██   ██ ███████   ████   ██ ███████ ██  ██████  ██   ████ ██ 

# Ci sono dei casi in cui la previsione va ricalibrata, ad esempio quando uso i pesi.
# Nel caso specifico di 'Caplin_arXiv_2022', c'è una formula specifica. Questa formula rimane valida anche per altri tipi
# di pesi, basta che la somma dei pesi date alle due classi sia 1 e che la loss usata sia la binary_crossentropy

try:
    if int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) == 0:
        soglia_pioggia_modelli = 0.2
    else:
        soglia_pioggia_modelli = np.round(pd.read_csv('./plot/studio_percentili_osservati_medie.csv', index_col=0).loc[int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')), 'media'], 2)
        print(f'soglia_pioggia_modelli = {soglia_pioggia_modelli}\n')
        
except configparser.NoOptionError:
    soglia_pioggia_modelli = 0.2

predict_di_ensemble = False

if 'training_ens.py' in os.listdir(cartella_dati_modelli_trainati):
    soglia_pioggia_modelli = 0.2
    print(f'soglia_pioggia_modelli = {soglia_pioggia_modelli} perché predict_di_ensemble = True\n')
    predict_di_ensemble = True
    numero_ensemble = int(config_training.get('TRAINING', 'numero_ensemble'))

lista_fold = list(np.arange(1, numero_fold + 1))

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

if not os.path.exists(f'{cartella_output_predict}/dict_predict_soglia_{soglia_pioggia_modelli}.pkl'):

    if predict_di_ensemble:

        if not os.path.exists(f'{cartella_output_predict}/dict_dict_predict_ensemble_soglia_{soglia_pioggia_modelli}.pkl'):
            dict_dict_predict_ensemble = {f'fold_{x}': {f'ens_{y}': {} for y in range(numero_ensemble)} for x in lista_fold}
    
            for n in range(numero_ensemble):
                dict_predict = {f'{y}_fold_{x}': {} for y in ['train', 'test'] for x in lista_fold}
    
                for k in lista_fold:
                    print('\nCARICO IL CLASSIFICATORE E IL REGRESSORE\n')
    
                    cartella_dati = f'{cartella_dati_modelli_trainati}/fold_{k}/ens_{n}'
    
                    modello_cla = load_model(f'{cartella_dati}/modello_cla.keras', custom_objects={'SOL': SOL, 'SOL_': SOL, 'dice_loss': f_modello_rete}) # ??? Non da problemi ma non sono certo si faccia così
                    modello_reg = load_model(f'{cartella_dati}/modello_reg.keras')
                    
                    scaler_cla = pickle.load(open(f'{cartella_dati}/scaler_cla.pkl', 'rb'))
                    scaler_reg = pickle.load(open(f'{cartella_dati}/scaler_reg.pkl', 'rb'))
    
                    print('\nCICLO DI PREDICT SU TUTTE LE STAZIONI DI TRAINING E DI TEST NEL FOLD\n')
    
                    stazioni_train_fold = dict_stazioni_kfoldate[f'train_fold_{k}']
                    stazioni_test_fold = dict_stazioni_kfoldate[f'test_fold_{k}']
                    df_dove_sono_le_stazioni = pd.concat([pd.DataFrame({'dove': 'train'}, index=stazioni_train_fold), pd.DataFrame({'dove': 'test'}, index=stazioni_test_fold)], axis=0)
                    assert len(stazioni_train_fold) > len(stazioni_test_fold)
                    
                    stazioni_da_prevedere = sorted(stazioni_train_fold + stazioni_test_fold)
                    
                    for s in stazioni_da_prevedere:
                    # for s in stazioni_da_prevedere[0:10]:
                        f_log_ciclo_for([['k = ', k, lista_fold],
                                         ['n = ', n, list(np.arange(numero_ensemble))],
                                         ['Stazione ', s, stazioni_da_prevedere]])
                        
                        ### PREPROCESSING DEL DATAFRAME DELLE FEATURES
                        df_feature_stazione, df_indici_stazione = f_creazione_df_feature(f'{cartella_dati_processati_per_il_training}/singole_stazioni', s)
                        
                        if df_feature_stazione.shape[0] == 0:
                            dict_predict[f"{df_dove_sono_le_stazioni.loc[s, 'dove']}_fold_{k}"][s] = None
                            print(f'La stazione {s} non ha l\'osservato oppure erano tutti NaN. Continuo.')
                            continue
                        
                        df_previsioni = f_predict_stazione(cartella_dati, predict_di_ensemble, s, k, df_feature_stazione, df_indici_stazione, config_training,
                                                           modello_cla, modello_reg, scaler_cla, scaler_reg, cartella_dati_modelli_trainati, cumulata_da_prevedere)
    
                        ### CONSERVO LE PREVISIONI
                        dict_predict[f"{df_dove_sono_le_stazioni.loc[s, 'dove']}_fold_{k}"][s] = df_previsioni
    
                    dict_dict_predict_ensemble[f'fold_{k}'][f'ens_{n}'] = dict_predict
    
            pickle.dump(dict_dict_predict_ensemble, open(f'{cartella_output_predict}/dict_dict_predict_ensemble_soglia_{soglia_pioggia_modelli}.pkl', 'wb'))

        else:
            dict_dict_predict_ensemble = pickle.load(open(f'{cartella_output_predict}/dict_dict_predict_ensemble_soglia_{soglia_pioggia_modelli}.pkl', 'rb'))

        # %% FACCIO LE MEDIE DI ENSEMBLE

        dict_predict = {f'{y}_fold_{x}': {} for y in ['train', 'test'] for x in lista_fold}

        for k in lista_fold:
            stazioni_train_fold = dict_stazioni_kfoldate[f'train_fold_{k}']
            stazioni_test_fold = dict_stazioni_kfoldate[f'test_fold_{k}']
            df_dove_sono_le_stazioni = pd.concat([pd.DataFrame({'dove': 'train'}, index=stazioni_train_fold), pd.DataFrame({'dove': 'test'}, index=stazioni_test_fold)], axis=0)
            assert len(stazioni_train_fold) > len(stazioni_test_fold)
            
            stazioni_da_prevedere = sorted(stazioni_train_fold + stazioni_test_fold)
        
            for s in stazioni_da_prevedere:
            # for s in stazioni_da_prevedere[0:10]:
                df_previsioni_ens = pd.DataFrame()
                
                for n in range(numero_ensemble):
                    df = copy.deepcopy(dict_dict_predict_ensemble[f'fold_{k}'][f'ens_{n}'][f"{df_dove_sono_le_stazioni.loc[s, 'dove']}_fold_{k}"][s])

                    if df is None:
                        break

                    df.columns = [f'{x}_{n}' for x in df.columns]
                    df_previsioni_ens = pd.concat([df_previsioni_ens, df], axis=1)
                    
                df_media_ensemble = pd.DataFrame()
                if df_previsioni_ens.shape[0] == 0:
                    dict_predict[f"{df_dove_sono_le_stazioni.loc[s, 'dove']}_fold_{k}"][s] = None
                    # print(f'La stazione {s} non ha l\'osservato oppure erano tutti NaN. Continuo.')
                    continue

                df_media_ensemble[f'{s}_cla_prob']       = df_previsioni_ens[[x for x in df_previsioni_ens if '_cla_prob' in x]].mean(axis=1)
                df_media_ensemble[f'{s}_cla_soglia']     = np.where(df_previsioni_ens[[x for x in df_previsioni_ens if '_cla_soglia' in x]].sum(axis=1).values >= int(np.ceil(numero_ensemble / 2)), 1, 0)
                df_media_ensemble[f'{s}_reg']            = df_previsioni_ens[[x for x in df_previsioni_ens if '_reg' in x and len(x) == 11]].mean(axis=1) # sì, è giusto 11 (lunghezza di {s}_reg_{n})
                df_media_ensemble[f'{s}_cla+soglia_reg'] = pd.DataFrame(np.where(df_media_ensemble[f'{s}_cla_soglia'] == 0, 0, df_media_ensemble[f'{s}_reg']), columns=[f'{s}_cla+soglia_reg'], index=df_media_ensemble.index)
                df_media_ensemble[f'{s}_obs_reg']        = df_previsioni_ens[f'{s}_obs_reg_0']
                df_media_ensemble[f'{s}_obs_cla']        = df_previsioni_ens[f'{s}_obs_cla_0']
                
                ### CONSERVO LE PREVISIONI
                dict_predict[f"{df_dove_sono_le_stazioni.loc[s, 'dove']}_fold_{k}"][s] = df_media_ensemble
        
    else:
        dict_predict = {f'{y}_fold_{x}': {} for y in ['train', 'test'] for x in lista_fold}
        
        for k in lista_fold:
            print('\nCARICO IL CLASSIFICATORE E IL REGRESSORE\n')
            
            cartella_dati = f'{cartella_dati_modelli_trainati}/fold_{k}'
            
            # Se uso SOL_ come loss non mi carica il modello trainato
            modello_cla = load_model(f'{cartella_dati}/modello_cla.keras', custom_objects={'SOL': SOL, 'SOL_': SOL, 'dice_loss': f_modello_rete}) # ??? Non da problemi ma non sono certo si faccia così
            modello_reg = load_model(f'{cartella_dati}/modello_reg.keras')
        
            scaler_cla = pickle.load(open(f'{cartella_dati}/scaler_cla.pkl', 'rb'))
            scaler_reg = pickle.load(open(f'{cartella_dati}/scaler_reg.pkl', 'rb'))
        
            print('\nCICLO DI PREDICT SU TUTTE LE STAZIONI DI TRAINING E DI TEST NEL FOLD\n')
            
            stazioni_train_fold = dict_stazioni_kfoldate[f'train_fold_{k}']
            stazioni_test_fold = dict_stazioni_kfoldate[f'test_fold_{k}']
            df_dove_sono_le_stazioni = pd.concat([pd.DataFrame({'dove': 'train'}, index=stazioni_train_fold), pd.DataFrame({'dove': 'test'}, index=stazioni_test_fold)], axis=0)
            assert len(stazioni_train_fold) > len(stazioni_test_fold)
            
            stazioni_da_prevedere = sorted(stazioni_train_fold + stazioni_test_fold)
            
            for s in stazioni_da_prevedere:
                f_log_ciclo_for([['k = ', k, lista_fold],
                                 ['Stazione ', s, stazioni_da_prevedere]])
            
                ### PREPROCESSING DEL DATAFRAME DELLE FEATURES
                df_feature_stazione, df_indici_stazione = f_creazione_df_feature(f'{cartella_dati_processati_per_il_training}/singole_stazioni', s)
                
                if df_feature_stazione.shape[0] == 0:
                    dict_predict[f"{df_dove_sono_le_stazioni.loc[s, 'dove']}_fold_{k}"][s] = None
                    print(f'La stazione {s} non ha l\'osservato oppure erano tutti NaN. Continuo.')
                    continue
                
                df_previsioni = f_predict_stazione(cartella_dati, predict_di_ensemble, s, k, df_feature_stazione, df_indici_stazione, config_training,
                                                   modello_cla, modello_reg, scaler_cla, scaler_reg, cartella_dati_modelli_trainati, cumulata_da_prevedere)

                ### CONSERVO LE PREVISIONI
                dict_predict[f"{df_dove_sono_le_stazioni.loc[s, 'dove']}_fold_{k}"][s] = df_previsioni
    
    pickle.dump(dict_predict, open(f'{cartella_output_predict}/dict_predict_soglia_{soglia_pioggia_modelli}.pkl', 'wb'))

else:
    print(f'\n {cartella_output_predict}/dict_predict_soglia_{soglia_pioggia_modelli}.pkl già creato.\n')

# %%
#  ██████  ██  ██████ ████████     ██████  ███████ ███    ██  ██████ ██   ██ ███    ███  █████  ██████  ██   ██ 
#  ██   ██ ██ ██         ██        ██   ██ ██      ████   ██ ██      ██   ██ ████  ████ ██   ██ ██   ██ ██  ██  
#  ██   ██ ██ ██         ██        ██████  █████   ██ ██  ██ ██      ███████ ██ ████ ██ ███████ ██████  █████   
#  ██   ██ ██ ██         ██        ██   ██ ██      ██  ██ ██ ██      ██   ██ ██  ██  ██ ██   ██ ██   ██ ██  ██  
#  ██████  ██  ██████    ██        ██████  ███████ ██   ████  ██████ ██   ██ ██      ██ ██   ██ ██   ██ ██   ██

if not os.path.exists(f'{cartella_output_predict}/dict_benchmark_soglia_{soglia_pioggia_modelli}.pkl'):
    
    stazioni_da_prevedere = [x.split('.')[0] for x in sorted(os.listdir(f'{cartella_dati_processati_per_il_training}/singole_stazioni'))]
    dict_benchmark = {y: {x: None for x in stazioni_da_prevedere} for y in modelli_benchmark}
    
    for m in modelli_benchmark:
        
        for s in stazioni_da_prevedere:
            f_log_ciclo_for([['Modello ', m, modelli_benchmark], ['Stazione ', s, stazioni_da_prevedere]])
            
            df_previsione_modello = pd.read_csv(f'estrazione_precipitazione/Cumulate/{regione}/{m}/{cumulata_da_prevedere}H/df_{forecast_lead_time}_{s}.csv', index_col=0, parse_dates=True)['A']
            df_previsioni = pd.DataFrame(np.nan, index=df_previsione_modello.index, columns=[f'{s}_{m}_cla', f'{s}_{m}_reg'])
            
            if soglia_pioggia_modelli == 0:
                df_previsioni[f'{s}_{m}_cla'] = pd.DataFrame(np.where(df_previsione_modello == 0, 0, 1).squeeze(), index=df_previsione_modello.index, columns=[df_previsione_modello.name]).astype(int)
            else:
                df_previsioni[f'{s}_{m}_cla'] = pd.DataFrame(np.where(df_previsione_modello >= soglia_pioggia_modelli, 1, 0).squeeze(), index=df_previsione_modello.index, columns=[df_previsione_modello.name]).astype(int)
            
            assert len(set(df_previsioni[f'{s}_{m}_cla'])) == 2
            df_previsioni[f'{s}_{m}_reg'] = df_previsione_modello
            
            df_previsioni = df_previsioni.astype(float)
            df_previsioni = df_previsioni.reindex(pd.date_range('2020-01-01', '2024-01-01', freq=f'{cumulata_da_prevedere}h'))
            
            dict_benchmark[m][s] = df_previsioni
            
    pickle.dump(dict_benchmark, open(f'{cartella_output_predict}/dict_benchmark_soglia_{soglia_pioggia_modelli}.pkl', 'wb'))

else:
    print(f'\n {cartella_output_predict}/dict_benchmark_soglia_{soglia_pioggia_modelli}.pkl già creato.\n')

os.system('paplay ./Positive_daniele.ogg')
os.system('paplay ./Positive_daniele.ogg')

print('\n\nDone predict.py')
