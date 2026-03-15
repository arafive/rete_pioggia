
import os
os.chdir('/media/daniele/Caradhras/rete_pioggia')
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
from funzioni import costruzione_dataset_singolo_modello

# %%

print('\n=== preprocessing.py ===\n')

# cartella_Costruzione_dataset_AIxtreame = '/media/daniele/Caradhras/Pioggia_AIxtreme' # Sono su Caradhras
cartella_Costruzione_dataset_AIxtreame = '/run/media/daniele.carnevale/Caradhras/Pioggia_AIxtreme' # Sono su Caradhras
assert os.path.exists(cartella_Costruzione_dataset_AIxtreame), 'Modifica il path di \'cartella_Costruzione_dataset_AIxtreame\.'

variabili_comuni_suolo = ['cape_', 'tcc_', 'hcc_', 'mcc_', 'lcc_', 'ws10_', 'dir10_', 't2m_', 'msl_', 'rh2m_', 'cosh', 'cosm', 'Latitude', 'Longitude', 'Altitude']
variabili_comuni_quota = ['ws_', 'dir_', 't_', 'gh_', 'q_', 'rh_', 'theta_', 'Tv_']


dict_variabili_modelli = {
    'ECMWF': {'variabili_suolo': variabili_comuni_suolo + ['tcw_', 'pt2PVU_', 'ws2PVU_', 'dir2PVU_'],
              'variabili_quota': variabili_comuni_quota + ['w_'],
              'livelli': [950, 900, 850, 700, 500],
              },
    'BOLAM': {'variabili_suolo': variabili_comuni_suolo,
              'variabili_quota': variabili_comuni_quota + ['w_', 'lapr_'],
              'livelli': [950, 900, 850, 700, 500],
              # La PV del BOLAM è solo a 925, 850, 700, 500, 300, 150
              },
    'MOLOCH': {'variabili_suolo': variabili_comuni_suolo,
               'variabili_quota': variabili_comuni_quota + ['lapr_'],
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

cartella_output_preprocessing = f_crea_cartella(f"./preprocessing/{regione}/{forecast_lead_time}/{cumulata_da_prevedere}H/k_{numero_fold}/anno_test_{anno_di_test}/{'_'.join(modelli_da_usare)}/feature_pioggia_{str(usa_pioggia_modelli)}")
cartella_output_preprocessing_singole_stazioni = f_crea_cartella(f'{cartella_output_preprocessing}/singole_stazioni')
f_copia_script_originali(['./config.ini', './preprocessing.py', './f_funzioni/f_common.py'], cartella_output_preprocessing)

# print('\nPRENDO LE INFORMAZIONI GEOGRAFICHE DELLE STAZIONI\n')

df_coordinate = pd.read_csv(f"{cartella_file_coordinate}/df_coordinate_estrazioni_{regione}.csv", index_col=0)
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

print('\nINIZIO IL CICLO DI ASSEMBLAMENTO\n')

for k in range(1, numero_fold + 1):
    df_tot_train = pd.DataFrame()

    for s in stazioni:
        df_singola_stazione = pd.DataFrame()

        for m in modelli_da_usare:

            f_log_ciclo_for([['Fold ', k, list(np.arange(1, numero_fold + 1))], ['Modello ', m, modelli_da_usare], ['Stazione ', s, stazioni]])

            percorso_file = f"{cartella_dati_modelli}/{m}_controllati_3/df_{forecast_lead_time}_{s}_{m}_{regione}.csv"
            percorso_pioggia = f'./estrazione_precipitazione/Cumulate/{regione}/{m}/{cumulata_da_prevedere}H'

            if m == 'BOLAM08':
                percorso_pioggia = f'./estrazione_precipitazione/Cumulate/{regione}/BOLAM/{cumulata_da_prevedere}H'

            variabili_suolo = dict_variabili_modelli[m]['variabili_suolo']
            variabili_quota = dict_variabili_modelli[m]['variabili_quota']
            livelli         = dict_variabili_modelli[m]['livelli']

            df_modello = costruzione_dataset_singolo_modello(s, m, forecast_lead_time, percorso_file, df_coordinate, config, usa_pioggia_modelli, percorso_pioggia, variabili_suolo, variabili_quota, livelli)

            df_singola_stazione = pd.concat([df_singola_stazione, df_modello], axis=1)

        # print('\nAGGIUNGO LE FEATURE COMUNI\n')

        df_variabili_comuni = pd.DataFrame(index=df_singola_stazione.index)

        if 'sinh' in variabili_comuni_suolo:
            df_variabili_comuni['sinh'] = np.sin(2 * np.pi * df_singola_stazione.index.hour / 24.0) * 100

        if 'cosh' in variabili_comuni_suolo:
            df_variabili_comuni['cosh'] = np.cos(2 * np.pi * df_singola_stazione.index.hour / 24.0) * 100

        if 'sinm' in variabili_comuni_suolo:
            df_variabili_comuni['sinm'] = np.sin(2 * np.pi * df_singola_stazione.index.month / 12.0) * 100

        if 'cosm' in variabili_comuni_suolo:
            df_variabili_comuni['cosm'] = np.cos(2 * np.pi * df_singola_stazione.index.month / 12.0) * 100

        if 'Latitude' in variabili_comuni_suolo:
            df_variabili_comuni['Latitude'] = int(df_coordinate.loc[s, 'Latitude'] * 100)

        if 'Longitude' in variabili_comuni_suolo:
            df_variabili_comuni['Longitude'] = int(df_coordinate.loc[s, 'Longitude'] * 100)

        if 'Altitude' in variabili_comuni_suolo:
            df_variabili_comuni['Altitude'] = int(df_coordinate.loc[s, 'Altitude'] * 100)

        df_singola_stazione = pd.concat([df_singola_stazione, df_variabili_comuni], axis=1)

        # print('\nAGGIUNGO L\'OSSERVATO\n')

        df_osservato = pd.read_csv(percorso_file, index_col=0, parse_dates=True, compression='gzip').astype(int)[colonna_variabile_da_prevedere]

        df_singola_stazione = pd.concat([df_singola_stazione, df_osservato], axis=1)
        df_singola_stazione = df_singola_stazione.replace({np.nan: -9999})

        if s in dict_stazioni_kfoldate[f'train_fold_{k}']:
            df_train = df_singola_stazione.loc[[x for x in df_singola_stazione.index if x.year in anni_di_train]]

            # print('\nTOLGO IL NOME DELLA STAZIONE DALLE COLONNE DI df_train ALTRIMENTI NON RIESCO A METTERLE TUTTE UNA SOTTO L\'ALTRA\n')

            df_train.columns = [x.replace(f'_{s}', '') for x in df_train.columns]
            df_tot_train     = pd.concat([df_tot_train, df_train], axis=0)
        else:
            if not os.path.exists(f'{cartella_output_preprocessing_singole_stazioni}/{s}.pkl'):
                df_singola_stazione.to_pickle(f'{cartella_output_preprocessing_singole_stazioni}/{s}.pkl')

    df_tot_train.to_pickle(f'{cartella_output_preprocessing}/train_k_{k}.pkl')

with open(f'{cartella_output_preprocessing}/dict_stazioni_kfoldate.pkl', 'wb') as f:
    pickle.dump(dict_stazioni_kfoldate, f)

os.system('paplay ./Positive_daniele.ogg')

print('\n\nDone preprocessing.py')
