
import os
os.chdir('/run/media/daniele.carnevale/Caradhras/rete_pioggia')
import ast
import pickle
import configparser

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold

cartella_repository = os.path.dirname(os.path.realpath('__file__')) # su Spyder funziona ma solo perchè ho impostato a mano la working directory
os.chdir(cartella_repository)

from funzioni import f_log_ciclo_for
from funzioni import f_crea_cartella
from funzioni import f_copia_script_originali

# %%

print('\n=== preprocessing.py ===\n')

# cartella_Costruzione_dataset_AIxtreame = '/media/daniele/Caradhras/Pioggia_AIxtreme' # Sono su Caradhras
cartella_Costruzione_dataset_AIxtreame = '/run/media/daniele.carnevale/Caradhras/Pioggia_AIxtreme' # Sono su Caradhras
assert os.path.exists(cartella_Costruzione_dataset_AIxtreame), 'Modifica il path di \'cartella_Costruzione_dataset_AIxtreame\.'

variabili_comuni_suolo = ['cape_', 'tcc_', 'hcc_', 'mcc_', 'lcc_', 'ws10_', 'dir10_', 't2m_', 'msl_', 'rh2m_']
variabili_comuni_quota = ['ws_', 'dir_', 't_', 'gh_', 'q_', 'rh_', 'theta_', 'Tv_']
variabili_tempo = ['cosh', 'cosm']
variabili_geo = ['Latitude', 'Longitude', 'Altitude']

dict_variabili_modelli = {
    'ECMWF': {'variabili_suolo': variabili_comuni_suolo + ['tcw_', 'pt2PVU_', 'ws2PVU_', 'dir2PVU_'],
              'variabili_quota': variabili_comuni_quota + ['w_'],
              'livelli': [950, 900, 850, 700, 500],
              },
    'BOLAM': {'variabili_suolo': variabili_comuni_suolo + ['lapr_'],
              'variabili_quota': variabili_comuni_quota + ['w_'],
              'livelli': [950, 900, 850, 700, 500],
              # La PV del BOLAM è solo a 925, 850, 700, 500, 300, 150
              },
    'MOLOCH': {'variabili_suolo': variabili_comuni_suolo + ['lapr_'],
               'variabili_quota': variabili_comuni_quota,
               'livelli': [950, 900, 850, 700, 500],
              }
}

# ===
# ====== CARICO IL FILE config.ini DI QUESTO SCRIPT DI PREPROCESSING

config = configparser.ConfigParser()
config.read('./config.ini')

regione                        = config.get('COMMON', 'regione')
cartella_file_coordinate       = config.get('PERCORSI', 'cartella_file_coordinate')
colonna_variabile_da_prevedere = config.get('COMMON', 'colonna_variabile_da_prevedere')
seed                           = int(config.get('COMMON', 'seed'))
cumulata_da_prevedere          = int(config.get('COMMON', 'cumulata_da_prevedere'))
numero_fold                    = int(config.get('COMMON', 'numero_fold'))
forecast_lead_time             = config.get('COMMON', 'forecast_lead_time')
cartella_dati_modelli          = f"{cartella_Costruzione_dataset_AIxtreame}/{config.get('PERCORSI', 'cartella_dati_modelli')}"
anno_di_test                   = int(config.get('COMMON', 'anno_di_test'))
anni_di_train                  = ast.literal_eval(config.get('COMMON', 'anni_di_train'))
modelli_da_usare               = ast.literal_eval(config.get('COMMON', 'modelli_da_usare'))
usa_pioggia_modelli            = config.getboolean('PREPROCESSING', 'usa_pioggia_modelli')
ora_start_forecast             = config.get('COMMON', 'ora_start_forecast')

cartella_osservati = '/run/media/daniele.carnevale/Caradhras/Osservazioni_Liguria/osservati'

cartella_output_preprocessing = f_crea_cartella(f"./preprocessing/{regione}/{forecast_lead_time}/{cumulata_da_prevedere}H/k_{numero_fold}/anno_test_{anno_di_test}/{'_'.join(modelli_da_usare)}/feature_pioggia_{str(usa_pioggia_modelli)}")
cartella_output_preprocessing_singole_stazioni = f_crea_cartella(f'{cartella_output_preprocessing}/singole_stazioni')
f_copia_script_originali(['./config.ini', './preprocessing.py', 'funzioni.py'], cartella_output_preprocessing)

# print('\nPRENDO LE INFORMAZIONI GEOGRAFICHE DELLE STAZIONI\n')

df_coordinate = pd.read_csv(f"{cartella_file_coordinate}/df_coordinate_estrazioni_{regione}.csv", index_col=0)
df_coordinate = df_coordinate.drop(['BOACM', 'MTMEZ', 'TANOR'], axis=0) # non hanno la precipitazione
stazioni      = df_coordinate.index[df_coordinate[colonna_variabile_da_prevedere]].tolist()

# print('\nCREO UN\'ISTANZA PER CREARE IL FOLD SULLE STAZIONI\n')

istanza_kfold            = KFold(numero_fold, random_state=seed, shuffle=True)
indici_stazioni_kfoldate = list(istanza_kfold.split(stazioni))

# print('\nCONSERVO LE STAZIONI K-FOLDATE IN UN DIZIONARIO\n')

dict_stazioni_kfoldate = {f'{y}_fold_{x}': None for y in ['train', 'test'] for x in range(1, numero_fold + 1)}

for k in range(1, numero_fold + 1):
    dict_stazioni_kfoldate[f'train_fold_{k}'] = [stazioni[x] for x in indici_stazioni_kfoldate[k - 1][0]]
    dict_stazioni_kfoldate[f'test_fold_{k}']  = [stazioni[x] for x in indici_stazioni_kfoldate[k - 1][1]]

del (k)

print('\nPREPARO E SALVO I DATASET DELLE SINGOLE STAZIONI\n')

for s in stazioni:
    df_singola_stazione = pd.DataFrame()
    
    for m in modelli_da_usare:

        f_log_ciclo_for([['Stazione ', s, stazioni], ['Modello ', m, modelli_da_usare]])
        flt = forecast_lead_time.replace('_', '-')
        percorso_file = f'{cartella_dati_modelli}/{m}/{ora_start_forecast}/{flt}/df_{flt}_{s}_{m}_{regione}.csv'
        
        variabili_suolo = dict_variabili_modelli[m]['variabili_suolo']
        variabili_quota = dict_variabili_modelli[m]['variabili_quota']
        livelli         = dict_variabili_modelli[m]['livelli']

        df_stazione_originale = pd.read_csv(f'{percorso_file}', index_col=0, parse_dates=True)
        
        ### Nella nuova estrazione gli osservati non sono stati ancora inseriti

        df_feature_suolo = df_stazione_originale[[x for x in df_stazione_originale.columns if f"{x.split('_')[0]}_" in variabili_suolo]]
        
        df_feature_quota = df_stazione_originale[[x for x in df_stazione_originale.columns if f"{x.split('_')[0]}_" in variabili_quota]]
        df_feature_quota = df_feature_quota[[x for x in df_feature_quota.columns if int(x.split('_')[2]) in livelli]]
        
        if usa_pioggia_modelli:
            df_pioggia = df_stazione_originale[[x for x in df_stazione_originale.columns if x[0:2] in ['tp', 'cp']]]

            df_modello = pd.concat([df_feature_suolo, df_feature_quota, df_pioggia], axis=1)
            
        else:
            df_modello = pd.concat([df_feature_suolo, df_feature_quota], axis=1)
            
        # df_modello.columns = [f'{x}_{m}' if x not in variabili_tempo + variabili_geo else x for x in df_modello.columns]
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
        
    df_osservato = pd.read_csv(f'{cartella_osservati}/{s}.csv', index_col=0, parse_dates=True)[colonna_variabile_da_prevedere]
    df_singola_stazione = pd.concat([df_singola_stazione, df_osservato], axis=1)
    df_singola_stazione = df_singola_stazione.dropna()

    df_singola_stazione.to_pickle(f'{cartella_output_preprocessing_singole_stazioni}/{s}.pkl')

# # # # # #
# # # # # #
# # # # # #

print('\nINIZIO IL CICLO DI ASSEMBLAMENTO\n')

for k in range(1, numero_fold + 1):
    df_tot_train = pd.DataFrame()
    
    for s in dict_stazioni_kfoldate[f'train_fold_{k}']:
        f_log_ciclo_for([['k ', k, list(np.arange(1, numero_fold + 1))], ['Stazione ', s, dict_stazioni_kfoldate[f'train_fold_{k}']]])
        
        df_singola_stazione = pickle.load(open(f'{cartella_output_preprocessing_singole_stazioni}/{s}.pkl', 'rb'))
        
        df_train = df_singola_stazione.loc[[x for x in df_singola_stazione.index if x.year in anni_di_train]]
        # print('\nTOLGO IL NOME DELLA STAZIONE DALLE COLONNE DI df_train ALTRIMENTI NON RIESCO A METTERLE TUTTE UNA SOTTO L\'ALTRA\n')

        df_train.columns = [x.replace(f'_{s}', '') for x in df_train.columns]
        df_tot_train     = pd.concat([df_tot_train, df_train], axis=0)
            
    df_tot_train.to_pickle(f'{cartella_output_preprocessing}/train_k_{k}.pkl')

with open(f'{cartella_output_preprocessing}/dict_stazioni_kfoldate.pkl', 'wb') as f:
    pickle.dump(dict_stazioni_kfoldate, f)

os.system('paplay ./Positive_daniele.ogg')

print('\n\nDone nuovo_preprocessing.py')
