
import os
import ast
import time
import copy
import pickle
import warnings
import configparser

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import precision_recall_curve
from sklearn.metrics import confusion_matrix
from sklearn.metrics import average_precision_score
from sklearn.metrics import brier_score_loss
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.calibration import calibration_curve

from tabulate import tabulate
from collections import Counter
from scipy.stats import gaussian_kde
from scipy.stats import rv_histogram
from matplotlib.transforms import Affine2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.axes_grid1.inset_locator import InsetPosition

cartella_repository = os.path.dirname(os.path.realpath('__file__')) # su Spyder funziona ma solo perchè ho impostato a mano la working directory
os.chdir(cartella_repository)

from funzioni import f_log_ciclo_for
from funzioni import f_crea_cartella
from funzioni import f_copia_script_originali
from funzioni import f_printa_sbilanciamento
from funzioni import f_errori_classificazione
from funzioni import f_errori_regressione
from funzioni import f_errori_classificazione_regressione
from funzioni import f_skill_score
from funzioni import f_printa_tempo_trascorso

# è un test
def f_albero_dict(dizionario):
    print()
    for c0 in dizionario.keys():
        print(f'{c0}')
        for c1 in dizionario[c0].keys():
            print(f'    {c1}')
            for c2 in dizionario[c0][c1].keys():
                print(f'        {c2}')

# %%
#  ██████  ██       ██████  ████████ 
#  ██   ██ ██      ██    ██    ██    
#  ██████  ██      ██    ██    ██    
#  ██      ██      ██    ██    ██    
#  ██      ███████  ██████     ██ 

print('\n=== plot.py ===\n')

# ===
# ====== CARICO IL FILE config.ini DI QUESTO SCRIPT DI PLOT
### L'unica cosa che interessa al plot e qual'è la cartella del predict che ha lo stesso ID della cartella del training

config = configparser.ConfigParser()
config.read('./config.ini')

cartella_dati_modelli_trainati = config.get('PLOTS', 'cartella_dati_modelli_trainati')
pop_up_figure                  = config.getboolean('PLOTS', 'pop_up_figure')
modelli_benchmark              = ast.literal_eval(config.get('PLOTS', 'modelli_benchmark'))

ID_training = cartella_dati_modelli_trainati.split('_')[-1]

# ===
# ====== CARICO IL FILE config.ini DELLO SCRIPT DEL TRAINING

config_training = configparser.ConfigParser()
config_training.read(f'{cartella_dati_modelli_trainati}/config.ini')

cartella_dati_processati_per_il_training = config_training.get('TRAINING', 'cartella_dati_processati_per_il_training')
# regione                                  = cartella_dati_processati_per_il_training.split('/')[2]
# forecast_lead_time                       = cartella_dati_processati_per_il_training.split('/')[3]
cumulata_da_prevedere                    = int(cartella_dati_processati_per_il_training.split('/')[4][0])
numero_fold                              = int(cartella_dati_processati_per_il_training.split('/')[5].split('_')[-1])
anno_test                                = int(cartella_dati_processati_per_il_training.split('/')[6].split('_')[-1])
# modelli_da_usare                         = cartella_dati_processati_per_il_training.split('/')[7].split('_')

predict_di_ensemble = False
if 'training_ens.py' in os.listdir(cartella_dati_modelli_trainati):
    predict_di_ensemble = True
    numero_ensemble = int(config_training.get('TRAINING', 'numero_ensemble'))

dict_stazioni_kfoldate = pickle.load(open(f'{cartella_dati_processati_per_il_training}/dict_stazioni_kfoldate.pkl', 'rb'))

if os.uname()[1] == 'skaftafell' or 'lenovo' in os.uname()[1]:
    pop_up_figure = True

cartella_output_plot = f_crea_cartella(f'./plot/plot_{ID_training}')
cartella_dati_predict = f'./predict/predict_{ID_training}'
assert os.path.exists(cartella_dati_predict)
f_copia_script_originali(['./config.ini', './plot.py', './funzioni.py'], cartella_output_plot)

print(f'''
Cartella "cartella_dati_modelli_preprocessati" : {cartella_dati_processati_per_il_training}
Cartella "cartella_dati_modelli_trainati"      : {cartella_dati_modelli_trainati}
Cartella "cartella_dati_predict"               : {cartella_dati_predict}
Cartella "cartella_output_plot"                : {cartella_output_plot}
''')

dict_tempi = {
    'regio': pd.date_range('2020-01-01', '2024-01-01', freq=f'{cumulata_da_prevedere}h'),
    'calib': pd.date_range(f'{anno_test}-01-01', f'{anno_test + 1}-01-01', freq=f'{cumulata_da_prevedere}h'),
    }

# ===
# ====== CARICO LE PREVISIONI DELLA RETE E DEI BENCHMARK

try:
    if int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) == 0:
        soglia_pioggia_modelli = 0.2
    else:
        soglia_pioggia_modelli = np.round(pd.read_csv('./plot/studio_percentili_osservati_medie.csv', index_col=0).loc[int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')), 'media'], 2)
        print(f'soglia_pioggia_modelli = {soglia_pioggia_modelli}\n')
        
except configparser.NoOptionError:
    soglia_pioggia_modelli = 0.2
    
dict_predict_rete     = pickle.load(open(f'{cartella_dati_predict}/dict_predict_soglia_{soglia_pioggia_modelli}.pkl', 'rb'))
dict_benchmark        = pickle.load(open(f'{cartella_dati_predict}/dict_benchmark_soglia_{soglia_pioggia_modelli}.pkl', 'rb'))
stazioni_da_prevedere = sorted(list(dict_predict_rete['train_fold_1'].keys()) + list(dict_predict_rete['test_fold_1'].keys()))
dict_colori           = {'rete': 'tab:blue', 'MOLOCH': 'tab:orange', 'MOLOCH_sfc': 'tab:orange', 'ECMWF': 'tab:green', 'BOLAM': 'tab:red', 'obs': 'tab:purple'}
dict_indici_ss_reg    = {'nmae': 0, 'nrmse': 0, 'pearson': 1}
dict_indici_ss_cla    = {'precision[1]': 1, 'recall[1]': 1, 'f1-score[1]': 1, 'precision[0]': 1, 'recall[0]': 1, 'f1-score[0]': 1, 'tss': 1, 'accuracy': 100}
lista_fold            = list(np.arange(1, numero_fold + 1))
indici_errori_percentili = ['mae', 'nmae']

lista_percentili = np.arange(0, 101, 1)

# mmm ci devo riflettere...
# Parlando con Andrea abbiamo deciso che le CDF (dove entrano esplicitamente i percentili) nei casi "pioggia sopra una certa soglia" non si possono fare
# Lascio comunque che la lista percentili cambi altrimenti devo modificare le procedure delle CDF.
if soglia_pioggia_modelli != 0.2:
    lista_percentili = np.arange(int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')), 101, 1)

del (ID_training, anno_test, config, cartella_dati_predict, cartella_repository)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

# %%
#  ███████ ████████ ██    ██ ██████  ██     ██████  ██████  ███████ ██      ██ ███    ███ ██ ███    ██  █████  ██████  ██ 
#  ██         ██    ██    ██ ██   ██ ██     ██   ██ ██   ██ ██      ██      ██ ████  ████ ██ ████   ██ ██   ██ ██   ██ ██ 
#  ███████    ██    ██    ██ ██   ██ ██     ██████  ██████  █████   ██      ██ ██ ████ ██ ██ ██ ██  ██ ███████ ██████  ██ 
#       ██    ██    ██    ██ ██   ██ ██     ██      ██   ██ ██      ██      ██ ██  ██  ██ ██ ██  ██ ██ ██   ██ ██   ██ ██ 
#  ███████    ██     ██████  ██████  ██     ██      ██   ██ ███████ ███████ ██ ██      ██ ██ ██   ████ ██   ██ ██   ██ ██

# %% Studio dei percentili osservati - Percentili stazione per stazione e poi faccio la media

### GIÀ FATTO, NON C'È BISOGNO CHE LO FACCIO OGNI VOLTA

# df_percentili_osservati = pd.DataFrame(index=lista_percentili)

# for s in stazioni_da_prevedere:
#     f_log_ciclo_for([['Stazione ', s, stazioni_da_prevedere]])
    
#     try:
#         df = pickle.load(open(f'{cartella_dati_processati_per_il_training}/singole_stazioni/{s}.pkl', 'rb'))[config_training.get('COMMON', 'colonna_variabile_da_prevedere')]
#         df = ((df.replace({-9999: np.nan})) / 100).dropna()
#         df = df[df >= soglia_pioggia_modelli].dropna()
#         sr = pd.Series(np.percentile(df.values, lista_percentili, method='averaged_inverted_cdf'), name=s)
#         df_percentili_osservati = pd.concat([df_percentili_osservati, sr], axis=1)
#     except IndexError:
#         continue

# ### Lo chiamo come sopra ma è la media
# percentili_osservati = df_percentili_osservati.mean(axis=1)
# percentili_notevoli = [0, 25, 50, 75, 80, 85, 90, 95, 100]

# fig, ax = plt.subplots()
# plt.plot(percentili_osservati, lista_percentili, color=dict_colori['obs'], label='obs', lw=1.5)

# plt.yticks(percentili_notevoli)
# df_percentili_notevoli = pd.DataFrame(percentili_osservati[percentili_notevoli], index=percentili_notevoli, columns=['valore'])
# df_percentili_notevoli.index.name = 'percentile'
# print(f"\ndf_percentili_notevoli:\n{tabulate(df_percentili_notevoli, tablefmt='simple', headers='keys')}\n")
# plt.tick_params(axis='y', labelsize=6.5)
# plt.tick_params(axis='x', labelsize=6.5)
# plt.margins(x=0.02)
# plt.ylabel('Percentili')
# plt.xlabel(config_training.get('COMMON', 'colonna_variabile_da_prevedere').split()[-1])
# plt.grid(which='major', axis='both', ls='--', lw=0.4)
# plt.title('CDF media osservata')

# plt.xlim(-2, 80)
# plt.xticks([0.2, 5] + list(np.arange(10, 90, 10)))
# ax.set_xticklabels(ax.get_xticks().astype(int))
# labels = [item.get_text() for item in ax.get_xticklabels()]
# labels[0] = '0.2'
# ax.set_xticklabels(labels)

# df_media = df_percentili_osservati.mean(axis=1)
# df_media.name = 'media'

# df_percentili_osservati = pd.concat([df_percentili_osservati, df_media], axis=1)
# df_percentili_osservati.to_csv('./plot/studio_percentili_osservati_medie.csv', index=True, header=True, na_rep=np.nan, mode='w')
# plt.savefig('./plot/studio_percentili_osservati_medie.png', dpi=300, format='png', bbox_inches='tight')

# if pop_up_figure:
#     plt.show()
# plt.close()

# del (ax, df_percentili_notevoli, df_percentili_osservati, s, df, percentili_notevoli, percentili_osservati, fig, labels, df_media, sr)

# %% Studio dei percentili di ECMWF - Percentili stazione per stazione e poi faccio la media

### GIÀ FATTO, NON C'È BISOGNO CHE LO FACCIO OGNI VOLTA

# df_percentili_ECMWF = pd.DataFrame(index=lista_percentili)

# for s in stazioni_da_prevedere:
#     f_log_ciclo_for([['Stazione ', s, stazioni_da_prevedere]])
#     try:
#         df = pickle.load(open(f'{cartella_dati_processati_per_il_training}/singole_stazioni/{s}.pkl', 'rb'))[f'pioggia_A_{s}_ECMWF']
#         df = ((df.replace({-9999: np.nan})) / 100).dropna()
#         df = df[df >= soglia_pioggia_modelli].dropna()
#         sr = pd.Series(np.percentile(df.values, lista_percentili, method='averaged_inverted_cdf'), name=s)
#         df_percentili_ECMWF = pd.concat([df_percentili_ECMWF, sr], axis=1)
#     except IndexError:
#         continue

# ### Lo chiamo come sopra ma è la media
# percentili_ECMWF = df_percentili_ECMWF.mean(axis=1)
# percentili_notevoli = [0, 25, 50, 75, 80, 85, 90, 95, 100]

# fig, ax = plt.subplots()
# plt.plot(percentili_ECMWF, lista_percentili, color=dict_colori['ECMWF'], label='ECMWF', lw=1.5)

# plt.yticks(percentili_notevoli)
# df_percentili_notevoli = pd.DataFrame(percentili_ECMWF[percentili_notevoli], index=percentili_notevoli, columns=['valore'])
# df_percentili_notevoli.index.name = 'percentile'
# print(f"\ndf_percentili_notevoli:\n{tabulate(df_percentili_notevoli, tablefmt='simple', headers='keys')}\n")
# plt.tick_params(axis='y', labelsize=6.5)
# plt.tick_params(axis='x', labelsize=6.5)
# plt.margins(x=0.02)
# plt.ylabel('Percentili')
# plt.xlabel(config_training.get('COMMON', 'colonna_variabile_da_prevedere').split()[-1])
# plt.grid(which='major', axis='both', ls='--', lw=0.4)
# plt.title('CDF media osservata')

# plt.xlim(-2, 80)
# plt.xticks([0.2, 5] + list(np.arange(10, 90, 10)))
# ax.set_xticklabels(ax.get_xticks().astype(int))
# labels = [item.get_text() for item in ax.get_xticklabels()]
# labels[0] = '0.2'
# ax.set_xticklabels(labels)

# df_media = df_percentili_ECMWF.mean(axis=1)
# df_media.name = 'media'

# df_percentili_ECMWF = pd.concat([df_percentili_ECMWF, df_media], axis=1)
# df_percentili_ECMWF.to_csv('./plot/studio_percentili_ECMWF_medie.csv', index=True, header=True, na_rep=np.nan, mode='w')
# plt.savefig('./plot/studio_percentili_ECMWF_medie.png', dpi=300, format='png', bbox_inches='tight')

# if pop_up_figure:
#     plt.show()
# plt.close()

# del (ax, df_percentili_notevoli, df_percentili_ECMWF, s, df, percentili_notevoli, percentili_ECMWF, fig, labels, df_media, sr)

# %% Studio sulla prevalenza prevista e osservata

dict_prevalenze = {f'fold_{y}': {x: {} for x in ['calib', 'regio']} for y in np.arange(1, numero_fold + 1)}

for k in lista_fold:
    stazioni_train_fold = dict_stazioni_kfoldate[f'train_fold_{k}']
    stazioni_test_fold = dict_stazioni_kfoldate[f'test_fold_{k}']
    
    df_dove_sono_le_stazioni = pd.concat([pd.DataFrame({'dove': 'train'}, index=stazioni_train_fold), pd.DataFrame({'dove': 'test'}, index=stazioni_test_fold)], axis=0)
    
    f_log_ciclo_for([['k = ', k, lista_fold]])
    
    for s in stazioni_da_prevedere:
        df_previsioni_benchmark = pd.DataFrame()
        df_previsioni_rete = copy.deepcopy(dict_predict_rete[f'{df_dove_sono_le_stazioni.loc[s][0]}_fold_{k}'][s])
        
        if df_previsioni_rete is None:
            # print(f'La stazione {s} non ha l\'osservato oppure erano tutti NaN. Continuo.')
            continue
    
        for t in ['regio', 'calib']:
            
            if (t == 'regio' and s in stazioni_test_fold) or (t == 'calib' and s in stazioni_train_fold):
                tempi = dict_tempi[t]
                df_previsioni_rete = df_previsioni_rete.loc[tempi].dropna()
                
                conteggio_osservato = pd.Series(df_previsioni_rete[f'{s}_obs_cla'].squeeze()).value_counts().loc[1]
                conteggio_previsto = pd.Series(df_previsioni_rete[f'{s}_cla_soglia'].squeeze()).value_counts().loc[1]
                
                prevalenza_osservata = np.round(conteggio_osservato / df_previsioni_rete.shape[0], 4)
                prevalenza_prevista = np.round(conteggio_previsto / df_previsioni_rete.shape[0], 4)
                
                array_prevalenze = np.array([[conteggio_previsto, conteggio_osservato], [prevalenza_prevista, prevalenza_osservata]])
                
                dict_prevalenze[f'fold_{k}'][t][s] = pd.DataFrame(array_prevalenze, columns=['previsto', 'osservato'], index=['conteggio', 'rapporto'])
                
            else:
                # print("Non è stata soddisfatta la condizione '(t == 'regio' and s in stazioni_test_fold) or (t == 'calib' and s in stazioni_train_fold)'")
                continue

### Calcolo le medie nei fold
df_prevalenza_media_calib = pd.DataFrame(np.nan, columns=['conteggio_previsto', 'conteggio_osservato', 'rapporto_previsto', 'rapporto_osservato'], index=[])
df_prevalenza_media_regio = pd.DataFrame(np.nan, columns=['conteggio_previsto', 'conteggio_osservato', 'rapporto_previsto', 'rapporto_osservato'], index=[])

for k in lista_fold:
    
    for t in ['calib', 'regio']:
        
        for s in dict_prevalenze[f'fold_{k}'][t].keys():
            
            df_tmp = pd.DataFrame(np.nan, columns=['conteggio_previsto', 'conteggio_osservato', 'rapporto_previsto', 'rapporto_osservato'], index=[])
            
            df_tmp.loc[f'{s}_{k}', 'conteggio_previsto'] = dict_prevalenze[f'fold_{k}'][t][s].loc['conteggio', 'previsto']
            df_tmp.loc[f'{s}_{k}', 'rapporto_previsto'] = dict_prevalenze[f'fold_{k}'][t][s].loc['rapporto', 'previsto']

            df_tmp.loc[f'{s}_{k}', 'conteggio_osservato'] = dict_prevalenze[f'fold_{k}'][t][s].loc['conteggio', 'osservato']
            df_tmp.loc[f'{s}_{k}', 'rapporto_osservato'] = dict_prevalenze[f'fold_{k}'][t][s].loc['rapporto', 'osservato']

            if t == 'calib':
                df_prevalenza_media_calib = pd.concat([df_prevalenza_media_calib, df_tmp], axis=0)
            
            elif t == 'regio':
                df_prevalenza_media_regio = pd.concat([df_prevalenza_media_regio, df_tmp], axis=0)

print(f"\nCalibrazione (media su {df_prevalenza_media_calib.shape[0]} stazioni)\n\n{tabulate(pd.DataFrame(df_prevalenza_media_calib.mean(axis=0)).T, tablefmt='simple', headers='keys', showindex=False)}\n")
print(f"\nRegionalizzazione (media su {df_prevalenza_media_regio.shape[0]} stazioni)\n\n{tabulate(pd.DataFrame(df_prevalenza_media_regio.mean(axis=0)).T, tablefmt='simple', headers='keys', showindex=False)}")

del (k, s, t, dict_prevalenze, df_tmp, df_prevalenza_media_calib, df_prevalenza_media_regio, conteggio_osservato, conteggio_previsto,
     prevalenza_osservata, prevalenza_prevista, array_prevalenze, df_previsioni_benchmark, df_previsioni_rete, tempi)

# %%
#  ██████  ██ ███████ ██  ██████  ███    ██  █████  ██████  ██ 
#  ██   ██ ██    ███  ██ ██    ██ ████   ██ ██   ██ ██   ██ ██ 
#  ██   ██ ██   ███   ██ ██    ██ ██ ██  ██ ███████ ██████  ██ 
#  ██   ██ ██  ███    ██ ██    ██ ██  ██ ██ ██   ██ ██   ██ ██ 
#  ██████  ██ ███████ ██  ██████  ██   ████ ██   ██ ██   ██ ██ 

# %% DIZIONARIO DELLE PREVISIONI

"""Struttura:

    fold ---> cla, reg ---> calib, regio ----> obs, rete, rete_grezza, modelli_benchmark ---> stazioni
                                                          * solo 'reg' ha 'rete_grezza'
"""

t_inizio = time.time()
dict_previsioni = {f'fold_{k}': {x: {y: {} for y in ['calib', 'regio']} for x in ['cla', 'reg']} for k in lista_fold}

for k in lista_fold:
    for p in ['cla', 'reg']:
        for t in ['calib', 'regio']:
            
            if p == 'cla':
                dict_previsioni[f'fold_{k}'][p][t] = {x: {} for x in ['obs', 'rete'] + modelli_benchmark}
            elif p == 'reg':
                dict_previsioni[f'fold_{k}'][p][t] = {x: {} for x in ['obs', 'rete', 'rete_grezza'] + modelli_benchmark}

# # # # # # # # # #
# # # # # # # # # #

for k in lista_fold:
    stazioni_train_fold = dict_stazioni_kfoldate[f'train_fold_{k}']
    stazioni_test_fold = dict_stazioni_kfoldate[f'test_fold_{k}']
    
    df_dove_sono_le_stazioni = pd.concat([pd.DataFrame({'dove': 'train'}, index=stazioni_train_fold), pd.DataFrame({'dove': 'test'}, index=stazioni_test_fold)], axis=0)
    
    f_log_ciclo_for([['dict_previsioni k = ', k, lista_fold]])
    
    for s in stazioni_da_prevedere:
        
        if dict_predict_rete[f'{df_dove_sono_le_stazioni.loc[s][0]}_fold_{k}'][s] is None:
            # print(f'La stazione {s} non ha l\'osservato oppure erano tutti NaN. Continuo.')
            continue
        
        for p in ['cla', 'reg']:
            
            for t in ['regio', 'calib']:
                '''
                Faccio una distinzione tra quali, per il fold selezionato, è corretto fare calibrazione o regionalizzazione.
                - Solo le stazioni di test hanno la regionalizzazione.
                - Solo le stazioni di training hanno la calibrazione.
                '''
                
                if (t == 'regio' and s in stazioni_test_fold) or (t == 'calib' and s in stazioni_train_fold):
                    tempi = dict_tempi[t]
        
                    if p == 'cla':
                        for m in ['obs', 'rete'] + modelli_benchmark:
                            df = pd.DataFrame()
                            df_previsioni = dict_predict_rete[f'{df_dove_sono_le_stazioni.loc[s][0]}_fold_{k}'][s]
                            
                            if m == 'rete':
                                df['probabilità'] = df_previsioni[f'{s}_cla_prob']
                                df[m] = df_previsioni[f'{s}_{p}_soglia']
                                
                            elif m == 'obs':
                                df[m] = df_previsioni[f'{s}_obs_{p}']
                                
                            else:
                                df[m] = dict_benchmark[m][s][f'{s}_{m}_{p}']
                                
                            df = df.loc[tempi]
                            dict_previsioni[f'fold_{k}'][p][t][m][s] = df
                        
                    elif p == 'reg':
                        for m in ['obs', 'rete', 'rete_grezza'] + modelli_benchmark:
                            df = pd.DataFrame()
                            df_previsioni = dict_predict_rete[f'{df_dove_sono_le_stazioni.loc[s][0]}_fold_{k}'][s]
                            
                            if m == 'rete':
                                df[m] = df_previsioni[f'{s}_cla+soglia_{p}']
                                
                            elif m == 'rete_grezza':
                                df[m] = df_previsioni[f'{s}_{p}']
                                
                            elif m == 'obs':
                                df[m] = df_previsioni[f'{s}_obs_{p}']
                                
                            else:
                                df[m] = dict_benchmark[m][s][f'{s}_{m}_{p}']
                                
                            df = df.loc[tempi]
                            dict_previsioni[f'fold_{k}'][p][t][m][s] = df
                        
### Faccio in modo che le previsioni e gli osservati, stazione per stazione, siano allineati

for k in lista_fold:
    
    for p in ['cla', 'reg']:
        
        for t in ['regio', 'calib']:
            
            for s in dict_previsioni[f'fold_{k}'][p][t]['rete'].keys():
                df = pd.DataFrame()

                for m in dict_previsioni[f'fold_{k}'][p][t].keys():
                    df = pd.concat([dict_previsioni[f'fold_{k}'][p][t][m][s], df], axis=1)
                    
                df = df.dropna()
                
                for m in dict_previsioni[f'fold_{k}'][p][t].keys():
                    if p == 'cla' and m == 'rete':
                        dict_previsioni[f'fold_{k}'][p][t]['rete'][s] = df[['probabilità', 'rete']]
    
                    else:
                        dict_previsioni[f'fold_{k}'][p][t][m][s] = df[m].to_frame()

f_printa_tempo_trascorso(t_inizio, time.time(), nota='dict_previsioni')

print()
del (t_inizio, k, s, p, t, m, df, stazioni_train_fold, stazioni_test_fold, df_dove_sono_le_stazioni, tempi, df_previsioni)

# %% DIZIONARIO DEI PERCENTILI

"""Struttura:

    fold ---> reg ---> calib, regio ---> obs, rete, rete_grezza + modelli_benchmark ---> NC ---> stazioni
    
"""

t_inizio = time.time()
dict_percentili = {f'fold_{k}': {'reg': {y: {m: {'NC': {}} for m in ['obs', 'rete', 'rete_grezza'] + modelli_benchmark} for y in ['calib', 'regio']}} for k in lista_fold}

for k in lista_fold:
    f_log_ciclo_for([['dict_percentili k = ', k, lista_fold]])
    
    for t in ['calib', 'regio']:
        
        for s in dict_previsioni[f'fold_{k}']['reg'][t]['rete'].keys():
            
            for m in ['obs', 'rete', 'rete_grezza'] + modelli_benchmark:
                df = dict_previsioni[f'fold_{k}']['reg'][t][m][s]
                df = df[m][df[m] >= soglia_pioggia_modelli].dropna()
                if df.shape == (0,):
                    print(f"warning: DIZIONARIO DEI PERCENTILI, [f'fold_{k}']['reg'][{t}][{m}]['NC'][{s}] ... df.shape == (0,)")
                else:
                    dict_percentili[f'fold_{k}']['reg'][t][m]['NC'][s] = np.percentile(df.values, lista_percentili, method='averaged_inverted_cdf')

f_printa_tempo_trascorso(t_inizio, time.time(), nota='dict_percentili')

print()
del (t_inizio, k, t, s, m, df)

# %% DIZIONARIO DEGLI ERRORI

"""Struttura:
    
    fold ---> cla ---> calib, regio ---> rete + modelli_benchmark              -------------------------> stazioni

         ---> reg ---> calib, regio ---> rete, rete_grezza + modelli_benchmark ---> NC, WCO, WCP, TP ---> stazioni
                      
"""

t_inizio = time.time()

dict_errori = {f'fold_{k}': {x: {y: {} for y in ['calib', 'regio']} for x in ['cla', 'reg']} for k in lista_fold}

for k in lista_fold:
    
    for p in ['cla', 'reg']:
    
        for t in ['regio', 'calib']:
            
            if p == 'cla':
                dict_errori[f'fold_{k}'][p][t] = {x: {} for x in ['rete'] + modelli_benchmark}
            elif p == 'reg':
                dict_errori[f'fold_{k}'][p][t] = {x: {y: {} for y in ['NC', 'WCO', 'WCP', 'TP']} for x in ['rete', 'rete_grezza'] + modelli_benchmark}

# Se la calibrazione è fatta sulle stazioni di training, per ogni stazione ci saranno {numero_fold}-1 calibrazioni.
# Invece ci sarà sempre un'unica regionalizzazione perché una stazione comparirà solo una volta nel generico fold di test.

for k in lista_fold:
    f_log_ciclo_for([['dict_errori k = ', k, lista_fold]])
    
    for p in ['cla', 'reg']:
        
        for t in ['regio', 'calib']:
            
            for s in dict_previsioni[f'fold_{k}'][p][t]['rete'].keys():
                
                for m in dict_previsioni[f'fold_{k}'][p][t]:
                    
                    if m == 'obs':
                        continue
                    
                    if p == 'cla':
                        df_errori = f_errori_classificazione(dict_previsioni[f'fold_{k}'][p][t]['obs'][s]['obs'],
                                                             dict_previsioni[f'fold_{k}'][p][t][m][s][m],
                                                             nome_df=f'errori_{p}_{t}_{m}')
                        
                        dict_errori[f'fold_{k}'][p][t][m][s] = df_errori
                    
                    elif p == 'reg':
                        
                        for d in ['NC', 'WCO', 'WCP', 'TP']:
                            df_concatenato = pd.concat([dict_previsioni[f'fold_{k}'][p][t][m][s][m], dict_previsioni[f'fold_{k}'][p][t]['obs'][s]['obs']], axis=1)

                            '''
                            NESSUNA CONDIZIONE
                                In questo caso prendo la serie prevista dai modelli per intero così com'è.
                                Le serie temporali avranno tutte la stessa lunghezza, indipendentemente dal modello, perché ho allineato le serie con
                                df e il dropna().
                            
                            WET CONDITION OSSERVATE
                                In questo caso condizioniamo sugli istanti di pioggia osservata. Rete e modelli possono anche aver previsto 0.
                                Le serie temporali avranno tutte la stessa lunghezza, indipendentemente dal modello.
                                
                            WET CONDITION PREVISTE
                                In questo caso condizioniamo sugli istanti di pioggia prevista.
                                Rispetto alle WCO, la lunghezze delle serie temporali analizzate varierà da modello a modelli.
                            
                            TRUE POSITIVE
                                In questo caso prendiamo solo gli istanti in cui il singolo modello (anche la rete) e la realtà davano entrambi pioggia.
                                Rispetto alle WCO, la lunghezze delle serie temporali analizzate varierà da modello a modello.
                            '''
                            
                            if d == 'NC':
                                df_errori = f_errori_regressione(dict_previsioni[f'fold_{k}'][p][t]['obs'][s]['obs'],
                                                                 dict_previsioni[f'fold_{k}'][p][t][m][s][m],
                                                                 nome_df=f'errori_{p}_{t}_{m}_{d}')
                            
                            elif d == 'WCO':
                                df_WCO = df_concatenato[df_concatenato['obs'] >= soglia_pioggia_modelli]
                                df_errori = f_errori_regressione(df_WCO['obs'], df_WCO[m], nome_df=f'errori_{p}_{t}_{m}_{d}')
                            
                            elif d == 'WCP':
                                df_WCP = df_concatenato[df_concatenato[m] > 0]
                                df_errori = f_errori_regressione(df_WCP['obs'], df_WCP[m], nome_df=f'errori_{p}_{t}_{m}_{d}')
                            
                            elif d == 'TP':
                                df_TP = df_concatenato[(df_concatenato[m] >= soglia_pioggia_modelli) & (df_concatenato['obs'] >= soglia_pioggia_modelli)]
                                df_errori = f_errori_regressione(df_TP['obs'], df_TP[m], nome_df=f'errori_{p}_{t}_{m}_{d}')
                                
                            dict_errori[f'fold_{k}'][p][t][m][d][s] = df_errori
                            
                            if soglia_pioggia_modelli == 0.2:
                                assert df_errori.loc['pearson'][0] != 0
                                
                            # i "RuntimeWarning: invalid value encountered in scalar divide" capitano
                            # perché le serie passate alla funzione degli errori sono vuote.
                    
f_printa_tempo_trascorso(t_inizio, time.time(), nota='dict_errori')

print()
del (t_inizio, k, p, t, m, s, d, df_errori, df_WCO, df_WCP, df_TP, df_concatenato)

# %% DIZIONARIO DEGLI SKILL SCORE

"""Struttura:
    
    fold ---> cla ---> calib, regio ---> modelli_benchmark               -------------------------> stazioni

         ---> reg ---> calib, regio ---> rete_grezza + modelli_benchmark ---> NC, WCO, WCP, TP ---> stazioni
                      
"""

t_inizio = time.time()

dict_skill_score = {f'fold_{k}': {x: {y: {} for y in ['calib', 'regio']} for x in ['cla', 'reg']} for k in lista_fold}

for k in lista_fold:
    
    for p in ['cla', 'reg']:
    
        for t in ['regio', 'calib']:
            
            if p == 'cla':
                dict_skill_score[f'fold_{k}'][p][t] = {x: {} for x in modelli_benchmark}
            elif p == 'reg':
                dict_skill_score[f'fold_{k}'][p][t] = {x: {y: {} for y in ['NC', 'WCO', 'WCP', 'TP']} for x in ['rete_grezza'] + modelli_benchmark}

for k in lista_fold:
    f_log_ciclo_for([['dict_skill_score k = ', k, lista_fold]])
    
    for p in ['cla', 'reg']:
        
        for t in ['calib', 'regio']:
            
            for m in dict_errori[f'fold_{k}'][p][t].keys():
                if m == 'rete':
                    continue

                if p == 'cla':
                    for s in dict_errori[f'fold_{k}'][p][t]['rete'].keys():

                        df_skill_score = pd.DataFrame(columns=[f'ss_{p}_{t}_{s}'])
                        
                        for nome_indice, indice_ottimale in dict_indici_ss_cla.items():
                            df_skill_score.loc[nome_indice] = f_skill_score(dict_errori[f'fold_{k}'][p][t]['rete'][s].loc[nome_indice][0],
                                                                            dict_errori[f'fold_{k}'][p][t][m][s].loc[nome_indice][0],
                                                                            indice_ottimale)
                            
                        dict_skill_score[f'fold_{k}'][p][t][m][s] = df_skill_score
                        
                elif p == 'reg':
                    for d in ['NC', 'WCO', 'WCP', 'TP']:
                        
                        for s in dict_errori[f'fold_{k}'][p][t]['rete'][d].keys():
                        
                            df_skill_score = pd.DataFrame(columns=[f'ss_{p}_{t}_{d}_{s}'])
                            
                            for nome_indice, indice_ottimale in dict_indici_ss_reg.items():
                                df_skill_score.loc[nome_indice] = f_skill_score(dict_errori[f'fold_{k}'][p][t]['rete'][d][s].loc[nome_indice][0],
                                                                                dict_errori[f'fold_{k}'][p][t][m][d][s].loc[nome_indice][0],
                                                                                indice_ottimale)
                                
                            dict_skill_score[f'fold_{k}'][p][t][m][d][s] = df_skill_score

f_printa_tempo_trascorso(t_inizio, time.time(), nota='dict_skill_score')

print()
del (t_inizio, k, p, t, s, m, d, df_skill_score, nome_indice, indice_ottimale)

# %% DIZIONARIO DEGLI ERRORI DEI PERCENTILI

"""Struttra:
    
    fold ---> reg ---> calib, regio ---> rete, rete_grezza + modelli_benchmark ---> NC ---> stazioni

"""

if not os.path.exists(f'{cartella_output_plot}/dict_errori_percentili.pkl'):
        
    t_inizio = time.time()
    
    dict_errori_percentili = {f'fold_{k}': {'reg': {y: {m: {'NC': {}} for m in ['rete', 'rete_grezza'] + modelli_benchmark} for y in ['calib', 'regio']}} for k in lista_fold}
    
    for k in lista_fold:
        
        for t in ['calib', 'regio']:
            f_log_ciclo_for([['dict_errori_percentili k = ', k, lista_fold],
                             ['t = ', t, ['calib', 'regio']]])
            
            for s in dict_percentili[f'fold_{k}']['reg'][t]['rete']['NC'].keys():
                
                for m in dict_percentili[f'fold_{k}']['reg'][t].keys():
                    if m == 'obs':
                        continue
    
                    df_errori_percentili_m_s = pd.DataFrame(np.nan, index=lista_percentili, columns=indici_errori_percentili)
                    
                    for i in lista_percentili:
                    
                        sr_obs = pd.Series(dict_percentili[f'fold_{k}']['reg'][t]['obs']['NC'][s], index=lista_percentili)
                        sr_m   = pd.Series(dict_percentili[f'fold_{k}']['reg'][t][m]['NC'][s], index=lista_percentili)
                        df_tmp = f_errori_regressione(sr_obs.loc[i], sr_m.loc[i]).squeeze()
    
                        for j in indici_errori_percentili:
                            df_errori_percentili_m_s.loc[i, j] = df_tmp.loc[j]
    
                    dict_errori_percentili[f'fold_{k}']['reg'][t][m]['NC'][s] = df_errori_percentili_m_s
    
    pickle.dump(dict_errori_percentili, open(f'{cartella_output_plot}/dict_errori_percentili.pkl', 'wb'))
    
    f_printa_tempo_trascorso(t_inizio, time.time(), nota='dict_errori_percentili')
    
    del (t_inizio, k, t, s, m, i, j, df_tmp, df_errori_percentili_m_s, sr_obs, sr_m)
    
else:
    print('\nCarico \'dict_errori_percentili\' già creato.\n')
    dict_errori_percentili = pickle.load(open(f'{cartella_output_plot}/dict_errori_percentili.pkl', 'rb'))

# %% DIZIONARIO DEGLI SKILL SCORE DEI PERCENTILI

"""Struttra:
    
    fold ---> reg ---> calib, regio ---> rete_grezza + modelli_benchmark ---> NC ---> stazioni

"""

t_inizio = time.time()

dict_skill_score_percentili = {f'fold_{k}': {'reg': {y: {m: {'NC': {}} for m in ['rete_grezza'] + modelli_benchmark} for y in ['calib', 'regio']}} for k in lista_fold}

for k in lista_fold:
    f_log_ciclo_for([['dict_skill_score_percentili k = ', k, lista_fold]])

    for t in ['calib', 'regio']:
        
        for s in dict_errori_percentili[f'fold_{k}']['reg'][t]['rete']['NC'].keys():
            
            for m in dict_errori_percentili[f'fold_{k}']['reg'][t].keys():
                if m == 'rete':
                    continue
                
                df_skill_score = pd.DataFrame(np.nan, index=lista_percentili, columns=['ss_mae'])
                
                for nome_indice, indice_ottimale in {'mae': 0}.items(): # gli skill score di mae o nmae sono identivi
                    
                    for i in lista_percentili:
                        
                        df_skill_score.loc[i, f'ss_{nome_indice}'] = f_skill_score(dict_errori_percentili[f'fold_{k}']['reg'][t]['rete']['NC'][s].loc[i, nome_indice],
                                                                                   dict_errori_percentili[f'fold_{k}']['reg'][t][m]['NC'][s].loc[i, nome_indice],
                                                                                   indice_ottimale)
                
                dict_skill_score_percentili[f'fold_{k}']['reg'][t][m]['NC'][s] = df_skill_score

f_printa_tempo_trascorso(t_inizio, time.time(), nota='dict_skill_score_percentili')

print()
del (t_inizio, k, t, s, m, df_skill_score, nome_indice, indice_ottimale, i)

# %% Classificazione
#   ██████ ██       █████  ███████ ███████ ██ ███████ ██  ██████  █████  ███████ ██  ██████  ███    ██ ███████ 
#  ██      ██      ██   ██ ██      ██      ██ ██      ██ ██      ██   ██    ███  ██ ██    ██ ████   ██ ██      
#  ██      ██      ███████ ███████ ███████ ██ █████   ██ ██      ███████   ███   ██ ██    ██ ██ ██  ██ █████   
#  ██      ██      ██   ██      ██      ██ ██ ██      ██ ██      ██   ██  ███    ██ ██    ██ ██  ██ ██ ██      
#   ██████ ███████ ██   ██ ███████ ███████ ██ ██      ██  ██████ ██   ██ ███████ ██  ██████  ██   ████ ███████

cartella_plot_classificazione = f_crea_cartella(f'{cartella_output_plot}/classificazione')
indici_cla_da_plotare         = ['precision[1]', 'recall[1]', 'f1-score[1]', 'accuracy']
dict_range_indici             = {'precision[1]': (0.1, 0.8), 'recall[1]': (0.3, 0.9), 'f1-score[1]': (0.2, 0.8), 'accuracy': (70, 100), 'tss': (0.2, 0.8)}
dict_range_ss                 = {'precision[1]': (-40, 70), 'recall[1]': (-50, 60), 'f1-score[1]': (-40, 70), 'accuracy': (-30, 70), 'tss': (-40, 70)}
stazioni_da_plottare          = sorted(list(dict_errori['fold_1']['cla']['calib']['rete']) + list(dict_errori['fold_1']['cla']['regio']['rete']))

try:
    if int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) == 70:
        dict_range_indici = {'precision[1]': (0.1, 0.8), 'recall[1]': (0.0, 0.8), 'f1-score[1]': (0.1, 0.7), 'accuracy': (90, 100), 'tss': (0.2, 0.8)}
        dict_range_ss     = {'precision[1]': (-40, 70), 'recall[1]': (-50, 60), 'f1-score[1]': (-40, 70), 'accuracy': (-30, 70), 'tss': (-40, 70)}
        
    elif int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) == 80:
        dict_range_indici = {'precision[1]': (0, 0.8), 'recall[1]': (0.0, 0.8), 'f1-score[1]': (0.0, 0.8), 'accuracy': (90, 100), 'tss': (0.2, 0.8)}
        dict_range_ss     = {'precision[1]': (-40, 50), 'recall[1]': (-50, 50), 'f1-score[1]': (-30, 50), 'accuracy': (-50, 70), 'tss': (-40, 70)}
        
    elif int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) == 90:
        dict_range_indici = {'precision[1]': (0, 1), 'recall[1]': (0, 1), 'f1-score[1]': (0, 1), 'accuracy': (95, 100), 'tss': (0.2, 0.8)}
        dict_range_ss     = {'precision[1]': (-80, 60), 'recall[1]': (-30, 60), 'f1-score[1]': (-30, 50), 'accuracy': (-100, 60), 'tss': (-40, 70)}
        
        # High Precision, Low Recall: A classifier with high precision and low recall is cautious in its predictions.
        # It’s confident about the few positive instances it predicts but might miss a substantial number of actual positives.
        # In our fraudulent transaction example, a high precision would mean that the flagged transactions are likely to be fraudulent,
        # but you might be missing many actual frauds.
except configparser.NoOptionError:
    pass

# %% Plot degli indici di errore di classificazione, stazione per stazione

p = 'cla'

df_indici_da_salvare = pd.DataFrame(np.nan, columns=['rete'] + modelli_benchmark, index=[f'{x}_{y}' for x in indici_cla_da_plotare for y in ['calib', 'regio']])

fig, axs = plt.subplots(len(indici_cla_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=True, sharey=False)
fig.suptitle('Indici - Nessun condizionamento', y=0.92)

for ind_i, i in enumerate(indici_cla_da_plotare):
    
    for ind_t, t in enumerate(['calib', 'regio']):
        
        asse = axs[ind_i, ind_t]
        
        # # # # # # #
        # # # # # # # Creo il DataFrame
        
        df = pd.DataFrame()
        
        for k in lista_fold:
            
            for s in dict_errori[f'fold_{k}'][p][t]['rete'].keys():
                
                for m in ['rete'] + modelli_benchmark:
                    
                    df.loc[f'{s}_{k}', m] = dict_errori[f'fold_{k}'][p][t][m][s].loc[i][0]
                    
        df_media = pd.DataFrame(columns=['rete'] + modelli_benchmark)
        df_sigma = pd.DataFrame(columns=['rete'] + modelli_benchmark)
        
        for s in stazioni_da_plottare:
            
            df_media.loc[s] = df.loc[[x for x in df.index if s in x]].mean()
            df_sigma.loc[s] = df.loc[[x for x in df.index if s in x]].std()
        
        # # # # # # #
        # # # # # # #
        
        for m in ['rete'] + modelli_benchmark:
            asse.fill_between(stazioni_da_plottare, df_media[m] - df_sigma[m], df_media[m] + df_sigma[m], facecolor=dict_colori[m], edgecolor='none', alpha=0.65)

        df_media = df_media.rename(columns={'MOLOCH_sfc': 'MOLOCH'}) 
        df_media.columns = [f'{x} ({np.round(df_media[x].mean(), 2)})' for x in df_media.columns]
        df_media.plot(ax=asse, lw=0.6, legend=True, color=[dict_colori[x] for x in ['rete'] + modelli_benchmark])
        
        df_indici_da_salvare.loc[f'{i}_{t}'] = [float(x.split()[1][1:-1]) for x in df_media.columns]
        
        asse.set_xticks(range(len(df_media)))
        asse.tick_params(labelbottom=False, bottom=False)
        asse.tick_params(axis='y', labelsize=7)
        asse.legend(prop={'size': 4.8}, ncol=len(['rete'] + modelli_benchmark), loc='lower center', columnspacing=0.8)
        asse.margins(x=0.02)
        
        # # # # # # #
        # # # # # # # Aggiustamenti
        
        if ind_i == len(indici_cla_da_plotare) - 1:
            asse.set_xlabel('Stations')
        
        if ind_i == 0:
            asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
        
        if ind_t == 1:
            asse.set_ylabel('accuracy [%]' if i == 'accuracy' else i, fontsize=8, weight='bold', labelpad=16)
            asse.tick_params(labelleft=False, left=True)
        
        if ind_t == 0:
            for c, v in dict_range_indici.items():
                if i == c:
                    asse.set_ylim(v)
                    axs[ind_i, ind_t + 1].set_ylim(v)
                    break
                else:
                    continue

plt.savefig(f'{cartella_plot_classificazione}/plot_cla_errori_stazioni.png', dpi=300, format='png', bbox_inches='tight')
df_indici_da_salvare.to_csv(f'{cartella_plot_classificazione}/plot_cla_errori_stazioni.csv', index=True, header=True, na_rep=np.nan, mode='w')

if pop_up_figure:
    plt.show()
plt.close()

del (p, df_indici_da_salvare, fig, axs, ind_i, i, ind_t, t, k, df, df_media, df_sigma, c, v, asse, m, s)

# %% Plot degli Skill Score degli indici di errore di classificazione della rete, stazione per stazione

p = 'cla'

df_indici_da_salvare = pd.DataFrame(np.nan, columns=modelli_benchmark, index=[f'{x}_{y}' for x in indici_cla_da_plotare for y in ['calib', 'regio']])

fig, axs = plt.subplots(len(indici_cla_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=True, sharey=False)
fig.suptitle('Skill Score [%] - Nessun condizionamento', y=0.92)

for ind_i, i in enumerate(indici_cla_da_plotare):
    
    for ind_t, t in enumerate(['calib', 'regio']):
        
        asse = axs[ind_i, ind_t]
        
        # # # # # # #
        # # # # # # # Creo il DataFrame
        
        df = pd.DataFrame()
        
        for k in lista_fold:
            
            for s in dict_skill_score[f'fold_{k}'][p][t]['ECMWF'].keys():
                
                for m in modelli_benchmark:
                    
                    df.loc[f'{s}_{k}', m] = dict_skill_score[f'fold_{k}'][p][t][m][s].loc[i][0]
        
        df_media = pd.DataFrame(columns=modelli_benchmark)
        df_sigma = pd.DataFrame(columns=modelli_benchmark)
        
        for s in stazioni_da_plottare:
            
            df_media.loc[s] = df.loc[[x for x in df.index if s in x]].mean()
            df_sigma.loc[s] = df.loc[[x for x in df.index if s in x]].std()
        
        # # # # # # #
        # # # # # # #
        
        for m in modelli_benchmark:
            asse.fill_between(stazioni_da_plottare, df_media[m] - df_sigma[m], df_media[m] + df_sigma[m], facecolor=dict_colori[m], edgecolor='none', alpha=0.65)

        df_media = df_media.rename(columns={'MOLOCH_sfc': 'MOLOCH'}) 
        df_media.columns = [f'{x} ({np.round(df_media[x].mean(), 2)})' for x in df_media.columns]
        df_media.plot(ax=asse, lw=0.6, legend=True, color=[dict_colori[x] for x in modelli_benchmark])
        
        df_indici_da_salvare.loc[f'{i}_{t}'] = [float(x.split()[1][1:-1]) for x in df_media.columns]
        
        asse.set_xticks(range(len(df_media)))
        asse.tick_params(labelbottom=False, bottom=False)
        asse.tick_params(axis='y', labelsize=7)
        asse.legend(prop={'size': 5.2}, ncol=len(modelli_benchmark), loc='lower center', columnspacing=0.8)
        asse.margins(x=0.02)
        
        asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
        
        # # # # # # #
        # # # # # # # Aggiustamenti
        
        if ind_i == len(indici_cla_da_plotare) - 1:
            asse.set_xlabel('Stations')
        
        if ind_i == 0:
            asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
        
        if ind_t == 1:
            asse.set_ylabel(i, fontsize=8, weight='bold', labelpad=16)
            asse.tick_params(labelleft=False, left=True)
        
        if ind_t == 0:
            for c, v in dict_range_ss.items():
                if i == c:
                    asse.set_ylim(v)
                    axs[ind_i, ind_t + 1].set_ylim(v)
                    break
                else:
                    continue

plt.savefig(f'{cartella_plot_classificazione}/plot_cla_ss_stazioni.png', dpi=300, format='png', bbox_inches='tight')
df_indici_da_salvare.to_csv(f'{cartella_plot_classificazione}/plot_cla_ss_stazioni.csv', index=True, header=True, na_rep=np.nan, mode='w')

if pop_up_figure:
    plt.show()
plt.close()

del (p, df_indici_da_salvare, fig, axs, ind_i, i, ind_t, t, k, df, df_media, df_sigma, c, v, asse, m, s)

# %% Plot degli indici di errore di classificazione, fold per fold

p = 'cla'

fig, axs = plt.subplots(len(indici_cla_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=True, sharey=False)
fig.suptitle('Indici - Nessun condizionamento', y=0.92)

for ind_i, i in enumerate(indici_cla_da_plotare):
    
    for ind_t, t in enumerate(['calib', 'regio']):
        
        asse = axs[ind_i, ind_t]
        
        # # # # # # #
        # # # # # # # Creo il DataFrame
        
        # In questo caso anche i valori dei modelli deterministici cambiano. Infatti è vero che la previsione sulla singola stazione per
        # il modello deterministico X è sempre la stessa, ma la media degli errori in un gruppo di stazioni può variare perché le stazioni
        # che formano il gruppo cambiano. Quindi per la rete ci sarà una doppia variazione che dipenderà dal modello del fold considerato
        # e dal gruppo di stazioni (di training in questo caso), mentre per i modelli deterministici la variabilità sarà dovuta solo al
        # variare delle stazioni che formano il gruppo di stazioni di training.
        
        df = pd.DataFrame()
        
        for k in lista_fold:
            
            for s in dict_errori[f'fold_{k}'][p][t]['rete'].keys():
                
                for m in ['rete'] + modelli_benchmark:
                    
                    df.loc[f'{s}_{k}', m] = dict_errori[f'fold_{k}'][p][t][m][s].loc[i][0]
        
        df_media = pd.DataFrame(columns=['rete'] + modelli_benchmark)
        df_sigma = pd.DataFrame(columns=['rete'] + modelli_benchmark)
        
        for k in lista_fold:
            
            df_media.loc[k] = df.loc[[x for x in df.index if str(k) in x]].mean()
            df_sigma.loc[k] = df.loc[[x for x in df.index if str(k) in x]].std()
        
        # # # # # # #
        # # # # # # #
        
        sp = 0.15
        dict_trans_m = {'rete': Affine2D().translate(-sp, 0.0) + asse.transData,
                        'MOLOCH_sfc': Affine2D().translate(-sp/3, 0.0) + asse.transData,
                        'ECMWF': Affine2D().translate(sp/3, 0.0) + asse.transData,
                        'BOLAM': Affine2D().translate(sp, 0.0) + asse.transData}
        
        for m in ['rete'] + modelli_benchmark:
            # ----
            # axs[ind_riga, ind_colonna].fill_between(np.arange(1, numero_fold + 1), df_valore[f'{m}_{riga}-sigma'], df_valore[f'{m}_{riga}+sigma'], edgecolor='none', alpha=0.65)
            # axs[ind_riga, ind_colonna].plot(np.arange(1, numero_fold + 1), df_valore[f'{m}_{riga}'], lw=0.6, label=f"{m} ({np.round(df_valore[f'{m}_{riga}'].mean(), 2)})", marker='.')
            
            # ----
            
            asse.errorbar(lista_fold, df_media[m].values, yerr=df_sigma[m].values,
                          marker='.', # '.', 'none'
                          markersize=5,
                          ls='none',
                          lw=0.6,
                          # capsize=4,
                          capthick=1,
                          label=f"{m} ({np.round(np.mean(df_media[m].values), 2)})",
                          transform=dict_trans_m[m],
                          color=dict_colori[m])
            
            ### Tentativo che non funziona dei boxplot
            # bplot = axs[ind_riga, ind_colonna].boxplot(df_valore[f'{m}_{riga}'], patch_artist=True)
            # for patch, color in zip(bplot['boxes'], dict_colori.values()):
            #         patch.set_facecolor(color)
        
        asse.set_xticks(range(len(df_media)))
        asse.tick_params(labelbottom=False, bottom=False)
        asse.tick_params(axis='y', labelsize=7)
        asse.legend(prop={'size': 4.6}, ncol=len(['rete'] + modelli_benchmark), loc='lower center', columnspacing=0.8)
        asse.margins(x=0.05)

        # # # # # # #
        # # # # # # # Aggiustamenti
            
        if ind_i == len(indici_cla_da_plotare) - 1:
            asse.set_xlabel('Folds')
            asse.set_xticks(lista_fold)
            asse.tick_params(labelbottom=True, bottom=True)
        
        if ind_i == 0:
            asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
        
        if ind_t == 1:
            asse.set_ylabel('accuracy [%]' if i == 'accuracy' else i, fontsize=8, weight='bold', labelpad=16)
            asse.tick_params(labelleft=False, left=True)

        if ind_t == 0:
            for c, v in dict_range_indici.items():
                if i == c:
                    asse.set_ylim(v)
                    axs[ind_i, ind_t + 1].set_ylim(v)
                    break
                else:
                    continue
            
plt.savefig(f'{cartella_plot_classificazione}/plot_cla_errori_fold.png', dpi=300, format='png', bbox_inches='tight')

if pop_up_figure:
    plt.show()
plt.close()

del (p, fig, axs, ind_i, i, ind_t, t, k, df, df_media, df_sigma, c, v, asse, m, s, sp, dict_trans_m)

# %% Plot degli Skill Score degli indici di errore di classificazione della rete, fold per fold

p = 'cla'

fig, axs = plt.subplots(len(indici_cla_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=True, sharey=False)
fig.suptitle('Skill Score [%] - Nessun condizionamento', y=0.92)

for ind_i, i in enumerate(indici_cla_da_plotare):
    
    for ind_t, t in enumerate(['calib', 'regio']):
        
        asse = axs[ind_i, ind_t]
        
        # # # # # # #
        # # # # # # # Creo il DataFrame
        
        df = pd.DataFrame()

        for k in lista_fold:
            
            for s in dict_errori[f'fold_{k}'][p][t]['ECMWF'].keys():
                
                for m in modelli_benchmark:
                    
                    df.loc[f'{s}_{k}', m] = dict_skill_score[f'fold_{k}'][p][t][m][s].loc[i][0]
        
        df_media = pd.DataFrame(columns=modelli_benchmark)
        df_sigma = pd.DataFrame(columns=modelli_benchmark)
        
        for k in lista_fold:
            
            df_media.loc[k] = df.loc[[x for x in df.index if str(k) in x]].mean()
            df_sigma.loc[k] = df.loc[[x for x in df.index if str(k) in x]].std()

        # # # # # # #
        # # # # # # #
        
        sp = 0.15
        dict_trans_m = {'rete': Affine2D().translate(-sp, 0.0) + asse.transData,
                        'MOLOCH_sfc': Affine2D().translate(-sp/3, 0.0) + asse.transData,
                        'ECMWF': Affine2D().translate(sp/3, 0.0) + asse.transData,
                        'BOLAM': Affine2D().translate(sp, 0.0) + asse.transData}
        
        for m in modelli_benchmark:
            asse.errorbar(lista_fold, df_media[m].values, yerr=df_sigma[m].values,
                          marker='.', # '.', 'none'
                          markersize=5,
                          ls='none',
                          lw=0.6,
                          # capsize=4,
                          capthick=1,
                          label=f"{m} ({np.round(np.mean(df_media[m].values), 2)})",
                          transform=dict_trans_m[m],
                          color=dict_colori[m])
            
        asse.set_xticks(range(len(df_media)))
        asse.tick_params(labelbottom=False, bottom=False)
        asse.tick_params(axis='y', labelsize=7)
        asse.legend(prop={'size': 5.5}, ncol=len(modelli_benchmark), loc='lower center', columnspacing=0.8)
        asse.margins(x=0.05)
        
        asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)

        # # # # # # #
        # # # # # # # Aggiustamenti
            
        if ind_i == len(indici_cla_da_plotare) - 1:
            asse.set_xlabel('Folds')
            asse.set_xticks(lista_fold)
            asse.tick_params(labelbottom=True, bottom=True)
        
        if ind_i == 0:
            asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
        
        if ind_t == 1:
            asse.set_ylabel(i, fontsize=8, weight='bold', labelpad=16)
            asse.tick_params(labelleft=False, left=True)

        if ind_t == 0:
            for c, v in dict_range_ss.items():
                if i == c:
                    asse.set_ylim(v)
                    axs[ind_i, ind_t + 1].set_ylim(v)
                    break
                else:
                    continue

plt.savefig(f'{cartella_plot_classificazione}/plot_cla_ss_fold.png', dpi=300, format='png', bbox_inches='tight')

if pop_up_figure:
    plt.show()
plt.close()

del (p, fig, axs, ind_i, i, ind_t, t, k, df, df_media, df_sigma, c, v, asse, m, s, sp, dict_trans_m)

# %% Reliability Diagram e Precision-Recall Curve per calibrazione e regionalizzazione

p             = 'cla'
bins_RD       = 20
lista_xticks  = np.arange(0, 1.1, 0.1)
bins_sub_ax   = np.arange(0, 1.1, 0.1)
lista_bins_RD = np.arange(0, 1 + 1 / bins_RD, 1 / bins_RD)

df_indici_da_salvare = pd.DataFrame(columns=['calib', 'regio'])

# # # # # # #
# # # # # # # Creo il dizionario con le cose che mi servono

dict_RD_PRC = {f'fold_{x}': {y: {} for y in ['calib', 'regio']} for x in lista_fold}

for k in lista_fold:
    f_log_ciclo_for([['dict_RD_PRC k = ', k, lista_fold]])
    
    if predict_di_ensemble:
        lista_soglie = []
        for n in range(numero_ensemble):
            soglia_migliore = pd.read_csv(f'{cartella_dati_modelli_trainati}/fold_{k}/ens_{n}/df_soglia_migliore.csv').loc[0, 'soglia_migliore']
            lista_soglie.append(soglia_migliore)
            
        dict_RD_PRC[f'fold_{k}']['soglia_migliore'] = np.round(np.mean(lista_soglie), 2)
        del (soglia_migliore, lista_soglie)

    else:
        dict_RD_PRC[f'fold_{k}']['soglia_migliore'] = pd.read_csv(f'{cartella_dati_modelli_trainati}/fold_{k}/df_soglia_migliore.csv').loc[0, 'soglia_migliore']

    for t in ['calib', 'regio']:
        
        array_obs          = np.array([])
        array_pred_cla     = np.array([])
        array_pred_cla_reg = np.array([])
        array_prob         = np.array([])
        
        array_precision = np.array([])
        array_recall    = np.array([])
        
        for s in dict_previsioni[f'fold_{k}'][p][t]['rete'].keys():
            
            array_obs          = np.concatenate((dict_previsioni[f'fold_{k}'][p][t]['obs'][s]['obs'].values, array_obs))
            array_pred_cla     = np.concatenate((dict_previsioni[f'fold_{k}'][p][t]['rete'][s]['rete'].values, array_pred_cla))
            array_pred_cla_reg = np.concatenate((dict_previsioni[f'fold_{k}']['reg'][t]['rete'][s]['rete'].values, array_pred_cla_reg))
            array_prob         = np.concatenate((dict_previsioni[f'fold_{k}'][p][t]['rete'][s]['probabilità'].values, array_prob))
            
        for i in lista_bins_RD: # li aumento? Così posso mediarli tra i fold
            array_precision = np.append(array_precision, precision_score(array_obs, np.where(array_prob > i, 1, 0), zero_division=1, pos_label=1))
            array_recall    = np.append(array_recall, recall_score(array_obs, np.where(array_prob > i, 1, 0), zero_division=1, pos_label=1))
            
        dict_RD_PRC[f'fold_{k}'][t]['obs'] = array_obs
        dict_RD_PRC[f'fold_{k}'][t]['prob'] = array_prob
        
        dict_RD_PRC[f'fold_{k}'][t]['prevalence[1]'] = np.round(f_errori_classificazione(array_obs, array_pred_cla).loc['prevalence[1]'][0], 3) # identica a: collections.Counter(array_obs)[1] / len(array_obs)
    
        # dict_RD_PRC[f'fold_{k}'][t]['precision'], dict_RD_PRC[f'fold_{k}'][t]['recall'], _ = precision_recall_curve(array_obs, array_prob, pos_label=1)
        dict_RD_PRC[f'fold_{k}'][t]['precision'], dict_RD_PRC[f'fold_{k}'][t]['recall'] = array_precision, array_recall
        
        dict_RD_PRC[f'fold_{k}'][t]['prob_obs'], dict_RD_PRC[f'fold_{k}'][t]['prob_pred'] = calibration_curve(array_obs, array_prob, n_bins=bins_RD) # n_bins non può essere una lista
        
        dict_RD_PRC[f'fold_{k}'][t]['AUC_PRC'] = average_precision_score(array_obs, array_prob)
        df_indici_da_salvare.loc[f'auc_{k}', t] = average_precision_score(array_obs, array_prob)
        
        dict_RD_PRC[f'fold_{k}'][t]['brier_score'] = brier_score_loss(array_obs, array_prob)
        df_indici_da_salvare.loc[f'brier_score_{k}', t] = brier_score_loss(array_obs, array_prob)
        
        try:
            distribuzione_y_pred_reg = np.percentile(array_pred_cla_reg[array_pred_cla_reg > 0], np.arange(0, 101, 1), method='averaged_inverted_cdf')
            # Prendo gli indici dell'array perché i percentili che uso sono esattamente da 0 a 100 a passo di 1
            sharpness_50 = np.mean(distribuzione_y_pred_reg[75] - distribuzione_y_pred_reg[25])
            sharpness_90 = np.mean(distribuzione_y_pred_reg[95] - distribuzione_y_pred_reg[5])
        except IndexError:
            sharpness_50 = np.nan
            sharpness_90 = np.nan
            
        dict_RD_PRC[f'fold_{k}'][t]['sharpness_50'] = sharpness_50
        dict_RD_PRC[f'fold_{k}'][t]['sharpness_90'] = sharpness_90
        
        df_indici_da_salvare.loc[f'sharpness_50_{k}', t] = sharpness_50
        df_indici_da_salvare.loc[f'sharpness_90_{k}', t] = sharpness_90

df_indici_da_salvare.to_csv(f'{cartella_plot_classificazione}/plot_RD_PRC.csv', index=True, header=True, na_rep=np.nan, mode='w')

# # # # # # # # # # # # # # #
# # # # # # # # # # # # # # #

fig, axs = plt.subplots(2, 2, figsize=(8, 10), sharex=True, sharey=False)
fig.suptitle('Nessun condizionamento', y=0.93)

for ind_t, t in enumerate(['calib', 'regio']):
    
    ax0 = axs[0, ind_t]
    ax1 = axs[1, ind_t]
    
    # # # # # # #
    # # # # # # # Creo il DataFrame
    
    df_array_RD  = pd.DataFrame()
    df_array_PRC = pd.DataFrame()
    df_singoli   = pd.DataFrame()

    for k in lista_fold:
        # print(t, k)
        
        df_array_RD[f'prob_obs_{k}'] = dict_RD_PRC[f'fold_{k}'][t]['prob_obs']
        df_array_RD[f'prob_pred_{k}'] = dict_RD_PRC[f'fold_{k}'][t]['prob_pred']
        df_array_PRC[f'recall_{k}'] = dict_RD_PRC[f'fold_{k}'][t]['recall']
        df_array_PRC[f'precision_{k}'] = dict_RD_PRC[f'fold_{k}'][t]['precision']
        
        df_singoli.loc[f'fold_{k}', 'AUC_PRC'] = dict_RD_PRC[f'fold_{k}'][t]['AUC_PRC']
        df_singoli.loc[f'fold_{k}', 'brier_score'] = dict_RD_PRC[f'fold_{k}'][t]['brier_score']
        df_singoli.loc[f'fold_{k}', 'prevalence[1]'] = dict_RD_PRC[f'fold_{k}'][t]['prevalence[1]']
        df_singoli.loc[f'fold_{k}', 'sharpness_50'] = dict_RD_PRC[f'fold_{k}'][t]['sharpness_50']
        df_singoli.loc[f'fold_{k}', 'sharpness_90'] = dict_RD_PRC[f'fold_{k}'][t]['sharpness_90']
        df_singoli.loc[f'fold_{k}', 'soglia_migliore'] = dict_RD_PRC[f'fold_{k}']['soglia_migliore']
        
    df_media_RD = pd.DataFrame()

    df_media_RD['prob_obs']  = df_array_RD[[x for x in df_array_RD.columns if 'prob_obs' in x]].mean(axis=1)
    df_media_RD['prob_pred'] = df_array_RD[[x for x in df_array_RD.columns if 'prob_pred' in x]].mean(axis=1)
    
    df_media_PRC = pd.DataFrame()
    
    df_media_PRC['precision'] = df_array_PRC[[x for x in df_array_PRC.columns if 'precision' in x]].mean(axis=1)
    df_media_PRC['recall']    = df_array_PRC[[x for x in df_array_PRC.columns if 'recall' in x]].mean(axis=1)

    # # # # # # #
    # # # # # # #
    
    ax0.plot(df_media_RD['prob_pred'], df_media_RD['prob_obs'], lw=1.5, marker='.', markersize=6, color='tab:blue')
    for k in lista_fold:
        axs[0, ind_t].plot(df_array_RD[f'prob_pred_{k}'], df_array_RD[f'prob_obs_{k}'], lw=1, marker='.', markersize=3, markeredgecolor='none', markerfacecolor='tab:blue', alpha=0.5, color='tab:blue')
        
    (titolo := 'Calibrazione') if t == 'calib' else (titolo := 'Regionalizzazione')
    try:
        ax0.set_title(f"{titolo}\nReliability Diagram (BS={df_singoli['brier_score'].mean().round(2)}, S50={df_singoli['sharpness_50'].mean().round(2)}, S90={df_singoli['sharpness_90'].mean().round(2)})", fontsize=8)
    except AttributeError:
        ax0.set_title(f"{titolo}\nReliability Diagram (BS={df_singoli['brier_score'].mean().round(2)})", fontsize=8)

    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.set_xticks(lista_xticks)
    ax0.set_yticks(lista_xticks)
    ax0.tick_params(axis='both', labelsize=7)
    ax0.set_xlabel('Forecast Probability')
    axs[0, 0].set_ylabel('Observed Rel. Frequency')
    ax0.plot([0, 1], [0, 1], color='black', ls='--', lw=1, zorder=-1)
        
    # # # # # # #
    # # # # # # #    

    axs[1, ind_t].plot(df_media_PRC['recall'], df_media_PRC['precision'], lw=1.5, color='tab:blue')
    for k in lista_fold:
        axs[1, ind_t].plot(df_array_PRC[f'recall_{k}'], df_array_PRC[f'precision_{k}'], lw=1, alpha=0.5, color='tab:blue')
        
    ax1.set_title(f"Precision-Recall Curve (AUC={df_singoli['AUC_PRC'].mean().round(2)})", fontsize=8)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xticks(lista_xticks)
    ax1.set_yticks(lista_xticks)
    ax1.tick_params(axis='both', labelsize=7)
    ax1.set_xlabel('Recall')
    ax1.set_ylabel('Precision')
    # ax1.plot([1, 0], [0, 1], color='black', ls='--', lw=1, zorder=-1) # la tolgo perché nella PRC non serve a niente

    # # # # # # #
    # # # # # # # Aggiustamenti

    df_migliore_precision_recall = pd.DataFrame()
    df_05_precision_recall = pd.DataFrame()
    
    for k in lista_fold:
        df_migliore_precision_recall.loc[f'fold_{k}', 'precision'] = precision_score(dict_RD_PRC[f'fold_{k}'][t]['obs'], np.where(dict_RD_PRC[f'fold_{k}'][t]['prob'] > dict_RD_PRC[f'fold_{k}']['soglia_migliore'], 1, 0), zero_division=1, pos_label=1)
        df_migliore_precision_recall.loc[f'fold_{k}', 'recall'] = recall_score(dict_RD_PRC[f'fold_{k}'][t]['obs'], np.where(dict_RD_PRC[f'fold_{k}'][t]['prob'] > dict_RD_PRC[f'fold_{k}']['soglia_migliore'], 1, 0), zero_division=1, pos_label=1)
        
        df_05_precision_recall.loc[f'fold_{k}', 'precision'] = precision_score(dict_RD_PRC[f'fold_{k}'][t]['obs'], np.where(dict_RD_PRC[f'fold_{k}'][t]['prob'] > 0.5, 1, 0), zero_division=1, pos_label=1)
        df_05_precision_recall.loc[f'fold_{k}', 'recall'] = recall_score(dict_RD_PRC[f'fold_{k}'][t]['obs'], np.where(dict_RD_PRC[f'fold_{k}'][t]['prob'] > 0.5, 1, 0), zero_division=1, pos_label=1)
        
    ax1.scatter(df_migliore_precision_recall['recall'].mean(), df_migliore_precision_recall['precision'].mean(), s=60, alpha=1, c='tab:green', marker='o', edgecolors='none', label=f"Soglia migliore val. ({df_singoli['soglia_migliore'].mean().round(2)})", zorder=2)
    ax1.scatter(df_05_precision_recall['recall'].mean(), df_05_precision_recall['precision'].mean(), s=60, alpha=1, c='tab:red', marker='o', edgecolors='none', label='Soglia ordinaria (0.5)', zorder=2)
    ax1.legend(loc='upper right', prop={'size': 6})
    
    ### Funzionano ma non sono bellissimi da vedere. Lascio per ora solo le medie
    # for k in lista_fold:
    #     ax1.scatter(df_migliore_precision_recall.loc[f'fold_{k}', 'recall'], df_migliore_precision_recall.loc[f'fold_{k}', 'precision'], s=30, alpha=0.75, marker='o', edgecolor='tab:green', facecolor='none', zorder=2)
    #     ax1.scatter(df_05_precision_recall.loc[f'fold_{k}', 'recall'], df_05_precision_recall.loc[f'fold_{k}', 'precision'], s=30, alpha=0.75, marker='o', edgecolor='tab:red', facecolor='none', zorder=2)
        
    prevalenza_1_media = df_singoli['prevalence[1]'].mean().round(3)
    ax1.axhline(y=prevalenza_1_media, color='black', linestyle='--', lw=0.6, zorder=-1)
    ax1.text(0.015, prevalenza_1_media + 0.015, f"$\wp$(+) = {prevalenza_1_media}", weight='bold', fontsize=7)
    
    ax0.axhline(y=prevalenza_1_media, color='black', ls='--', lw=0.6, zorder=-1)
    ax0.axvline(x=prevalenza_1_media, color='black', ls='--', lw=0.6, zorder=-1)
    punto_medio_destra = prevalenza_1_media + (1 - prevalenza_1_media) / 2
    punto_medio_sinistra = prevalenza_1_media / 2
    ax0.plot([0, 1], [punto_medio_sinistra, punto_medio_destra], color='black', ls='-', lw=0.6, zorder=-1)
    
    # Pezzettino in basso
    ax0.fill_between([0, prevalenza_1_media], [punto_medio_sinistra, prevalenza_1_media], facecolor='gray', edgecolor='none', alpha=0.2, zorder=-2)
    # Pezzettino in alto
    ax0.fill_between([prevalenza_1_media, 1], [prevalenza_1_media, punto_medio_destra], 1, facecolor='gray', edgecolor='none', alpha=0.2, lw=0.0, zorder=-2)

    # # =========
    # # Per mettere l'istogramma in un angolino 
    # # sub_ax = inset_axes(parent_axes=axs[0],
    # #                     width="40%",
    # #                     height="10%",
    # #                     borderpad=1)
    # # sub_ax.set_axes_locator(InsetPosition(axs[0], [0.43, 0.06, 0.4, 0.2]))
    # # sub_ax.hist(df_k['y_pred_prob'], bins=bins_sub_ax, log=True, edgecolor='black', linewidth=0.8)
    # # sub_ax.set_xticks([0, 1])
    # # sub_ax.set_ylim(pow(10, 2), pow(10, 6))
    # # sub_ax.set_yticks([pow(10, 2), pow(10, 4), pow(10, 6)])
    # # sub_ax.set_ylabel('Count', fontsize=7)
    # # sub_ax.yaxis.set_label_position('right')
    # # sub_ax.margins(x=0.00)
    # # sub_ax.spines['top'].set_visible(False)
    # # sub_ax.spines['left'].set_visible(False)
    # # sub_ax.tick_params(labelleft=False, left=False, labelright=True, right=True)
    # # sub_ax.tick_params(axis='both', labelsize=7, length=2)
    
    # # =========
    
    concat_prob = np.array([])
    for k in lista_fold:
        concat_prob = np.concatenate((concat_prob, dict_RD_PRC[f'fold_{k}'][t]['prob']))
    
    # !!! Per fare le barrette anche per l'istogramma vedi: https://stackoverflow.com/questions/11774822/matplotlib-histogram-with-errorbars
    ax_conteggio = ax0.twinx()
    ax_conteggio.hist(concat_prob, bins=lista_bins_RD, log=True, alpha=0.4, density=False, color='tab:blue', rwidth=0.6, align='mid')
    ax_conteggio.yaxis.set_label_position('right')
    ax_conteggio.set_ylim(pow(10, 2), pow(10, 6))
    ax_conteggio.set_xlim(0, 1)
    ax_conteggio.set_yticks([pow(10, 2), pow(10, 4), pow(10, 6)])
    if ind_t == 1: ax_conteggio.set_ylabel('Count', fontsize=7)
    ax_conteggio.margins(x=0.0)    
    
plt.savefig(f'{cartella_plot_classificazione}/plot_RD_PRC.png', dpi=300, format='png', bbox_inches='tight')
df_indici_da_salvare.to_csv(f'{cartella_plot_classificazione}/plot_RD_PRC.csv', index=True, header=True, na_rep=np.nan, mode='w')

print()
if pop_up_figure:
    plt.show()
plt.close()

del (p, bins_RD, lista_xticks, bins_sub_ax, lista_bins_RD, df_indici_da_salvare, k, t, s, i,
     array_obs, array_pred_cla, array_pred_cla_reg, array_prob, array_precision, array_recall,
     fig, axs, ax0, ax1, concat_prob, ax_conteggio, ind_t, df_migliore_precision_recall,
     df_05_precision_recall, prevalenza_1_media, df_array_RD, df_array_PRC, df_singoli,
     df_media_RD, df_media_PRC, sharpness_50, sharpness_90, punto_medio_destra, punto_medio_sinistra,
     titolo, distribuzione_y_pred_reg)

# %% TP, FP, TN, FN nel range di valori [0, N] mediato su tutti i fold per calibrazione e regionalizzazione

range_mm = [0, soglia_pioggia_modelli, 1, 2, 5, 10, 15, 20, 25, 30]

try:
    if int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) in [55, 60, 65, 70, 75]:
        range_mm = [0, soglia_pioggia_modelli, 5, 10, 15, 20, 25, 30, 40, 50]
        
    elif int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) in [80, 85]:
        range_mm = [0, soglia_pioggia_modelli, 10, 15, 20, 25, 30, 40, 50]
        
    elif int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) == 90:
        # soglia_pioggia_modelli ~= 8.13
        range_mm = [0, soglia_pioggia_modelli, 15, 20, 25, 30, 40, 50]
        
    elif int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) == 95:
        # soglia_pioggia_modelli ~= 13.1
        range_mm = [0, soglia_pioggia_modelli, 20, 25, 30, 40, 50]

except configparser.NoOptionError:
    soglia_pioggia_modelli = 0.2
         
intervalli_mm = [f'[{x}, {y})' for x,y in zip(range_mm[:-1], range_mm[1:])]

dict_range_mm = {y: {z: {i: {x: 0 for x in ['tn', 'fp', 'fn', 'tp', 'tot_population']} for i in intervalli_mm} for z in ['rete'] + modelli_benchmark} for y in ['calib', 'regio']}

for k in lista_fold:
    f_log_ciclo_for([['dict_range_mm k = ', k, lista_fold]])
    
    for t in ['calib', 'regio']:
        
        for s in dict_previsioni[f'fold_{k}']['cla'][t]['rete'].keys():
            
            df_obs_cla = dict_previsioni[f'fold_{k}']['cla'][t]['obs'][s]['obs']
            df_obs_reg = dict_previsioni[f'fold_{k}']['reg'][t]['obs'][s]['obs']
            
            for m in ['rete'] + modelli_benchmark:
                df_m = dict_previsioni[f'fold_{k}']['reg'][t][m][s][m]
                df_m_cla = dict_previsioni[f'fold_{k}']['cla'][t][m][s][m]
                
                df_m = pd.concat([df_m, pd.cut(x=df_m, bins=range_mm, precision=3, right=False)], axis=1) # right=False -> [a, b)]
                df_m = pd.concat([df_m, df_obs_cla, df_m_cla], axis=1)
                
                df_m.columns = [m, 'bins', 'obs', f'{m}_cla']
                
                gruppi_m = list(df_m.groupby('bins'))
                
                for gruppo, intervallo in zip(gruppi_m, intervalli_mm):
                    if not gruppo[1].shape[0] == 0:
                        tn, fp, fn, tp = confusion_matrix(gruppo[1]['obs'], gruppo[1][f'{m}_cla'], labels=[0, 1]).ravel()
                        
                        dict_range_mm[t][m][intervallo]['tn'] += tn
                        dict_range_mm[t][m][intervallo]['fp'] += fp
                        dict_range_mm[t][m][intervallo]['fn'] += fn
                        dict_range_mm[t][m][intervallo]['tp'] += tp
                        dict_range_mm[t][m][intervallo]['tot_population'] += gruppo[1]['obs'].size
                        
width_barra = 0.2
interv_mm = len(range_mm) - 1

fig, axs = plt.subplots(len(['rete'] + modelli_benchmark), len(['calib', 'regio']), figsize=(9, 9), sharex=False, sharey=True)
fig.suptitle('Nessun condizionamento', y=0.92)

for ind_t, t in enumerate(['calib', 'regio']):
    
    for ind_m, m in enumerate(['rete'] + modelli_benchmark):
        asse = axs[ind_m, ind_t]
        
        df_range = pd.DataFrame(np.nan, index=intervalli_mm, columns=['tn', 'fp', 'fn', 'tp'])
        
        for i in intervalli_mm:
            try:
                df_range.loc[i, 'tn'] = dict_range_mm[t][m][i]['tn'] / dict_range_mm[t][m][i]['tot_population']
            except ZeroDivisionError:
                df_range.loc[i, 'tn'] = np.nan

            try:
                df_range.loc[i, 'fp'] = dict_range_mm[t][m][i]['fp'] / dict_range_mm[t][m][i]['tot_population']
            except ZeroDivisionError:
                df_range.loc[i, 'fp'] = np.nan
                
            try:
                df_range.loc[i, 'fn'] = dict_range_mm[t][m][i]['fn'] / dict_range_mm[t][m][i]['tot_population']
            except ZeroDivisionError:
                df_range.loc[i, 'fn'] = np.nan

            try:
                df_range.loc[i, 'tp'] = dict_range_mm[t][m][i]['tp'] / dict_range_mm[t][m][i]['tot_population']
            except ZeroDivisionError:
                df_range.loc[i, 'tp'] = np.nan

            # df_range.loc[i, 'tn'] = dict_range_mm[t][m][i]['tn'] / dict_range_mm[t][m][i]['tot_population']
            # df_range.loc[i, 'fp'] = dict_range_mm[t][m][i]['fp'] / dict_range_mm[t][m][i]['tot_population']
            # df_range.loc[i, 'fn'] = dict_range_mm[t][m][i]['fn'] / dict_range_mm[t][m][i]['tot_population']
            # df_range.loc[i, 'tp'] = dict_range_mm[t][m][i]['tp'] / dict_range_mm[t][m][i]['tot_population']
                
        dict_bar = {'edgecolor': 'black', 'lw': 0.5} # {}
        
        asse.bar(np.arange(interv_mm) + width_barra/2, df_range['tp'], width_barra, label='TP', **dict_bar, zorder=2)
        asse.bar(np.arange(interv_mm) - width_barra/2, df_range['fp'], width_barra, label='FP', **dict_bar, zorder=2)
        asse.bar(np.arange(interv_mm) + width_barra + width_barra/2, df_range['tn'], width_barra, label='TN', **dict_bar, zorder=2)
        asse.bar(np.arange(interv_mm) - width_barra - width_barra/2, df_range['fn'], width_barra, label='FN', **dict_bar, zorder=2)
        
        asse.set_ylim(0, 1.2)
        asse.set_yticklabels(np.arange(0, 120, 20), fontsize=7) # TODO Aggiusta questo warning
        asse.grid(which='major', axis='y', ls='--', lw=0.5)
        asse.tick_params(axis='y', length=0)
        
        if ind_m in [1, 3]:
            asse.set_xticks(range(interv_mm))
            asse.set_xticklabels(intervalli_mm, fontsize=6)
            labels = [item.get_text() for item in asse.get_xticklabels()]
            labels[-1] = f'> {range_mm[-1]}'
            asse.set_xticklabels(labels)

            if ind_m == len(['rete'] + modelli_benchmark) - 1:
                asse.set_xlabel(f'Intervalli [mm/{cumulata_da_prevedere}h]')

        else:
            asse.tick_params(labelbottom=False, bottom=False)
        
        axs[0, ind_t].legend(loc='upper center', prop={'size': 7}, ncol=4)
        axs[ind_m, 0].set_ylabel('Conteggio normalizzato [%]', fontsize=7)
        axs[ind_m, 1].set_ylabel('MOLOCH' if m == 'MOLOCH_sfc' else m, fontsize=9, weight='bold', labelpad=20)
    
    axs[0, ind_t].set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
    

plt.savefig(f'{cartella_plot_classificazione}/plot_tn_fp_fn_tp_range.png', dpi=300, format='png', bbox_inches='tight')

if pop_up_figure:
    plt.show()
plt.close()

del (intervallo, intervalli_mm, gruppi_m, gruppo, df_m, df_m_cla, df_obs_cla, df_obs_reg, tp, tn, fp, fn, s, t, k,
     df_range, ind_t, interv_mm, width_barra, ind_m, m, axs, fig, asse, labels, dict_bar, i)

# %% PDF e CDF CONDIZIONATE

semilogy = True
lista_bins_pdf = list(np.arange(0.2, 20 + 0.02, 0.02)) # non ho visto cosa succede se cambio questa lista con una più lunga o più corta
xlim = (soglia_pioggia_modelli, 10)
xticks = [soglia_pioggia_modelli, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

try:
    if int(config_training.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) != 0:
        lista_bins_pdf = list(np.linspace(soglia_pioggia_modelli, 50, 991))
        xlim = (soglia_pioggia_modelli, 50)
        xticks = range_mm[1:]

except configparser.NoOptionError:
    soglia_pioggia_modelli = 0.2
    
for c in ['WCP', 'WCO', 'TP', 'FP', 'FN']:
    f_log_ciclo_for([['c = ', c, ['WCP', 'WCO', 'TP', 'FP', 'FN']]])
    
    fig, axs = plt.subplots(len(['pdf', 'cdf']), len(['calib', 'regio']), figsize=(9, 7), sharex=True, sharey=False)
    fig.suptitle(f'Nessun condizionamento - {c}', y=0.95)
    
    for ind_t, t in enumerate(['calib', 'regio']):
        
        ax0 = axs[0, ind_t]
        ax1 = axs[1, ind_t]
        
        # # # # # # #
        # # # # # # # Creo il dizionario
        
        diz = {f'fold_{y}': {z: {x: np.array([]) for x in ['obs', 'rete'] + modelli_benchmark} for z in ['calib', 'regio']} for y in lista_fold}
        
        for k in lista_fold:
            
            for s in dict_previsioni[f'fold_{k}']['reg'][t]['rete'].keys():
                
                for m in diz[f'fold_{k}'][t].keys():
                    
                    df_o = dict_previsioni[f'fold_{k}']['reg'][t]['obs'][s]['obs']
                    df_m = dict_previsioni[f'fold_{k}']['reg'][t][m][s][m]
                    
                    if c == 'WCP':
                        df_m = df_m[df_m >= soglia_pioggia_modelli]
                    
                    elif c == 'WCO':
                        df_o = df_o[df_o >= soglia_pioggia_modelli]
                        df_m = df_m.loc[df_o.index]
                    
                    elif c == 'TP':
                        df_m = pd.concat([df_m, df_o], axis=1)
                        df_m = df_m[(df_m.iloc[:, 0] >= soglia_pioggia_modelli) & (df_m.iloc[:, 1] >= soglia_pioggia_modelli)]
                        df_m = df_m.iloc[:, 0]
                        
                    elif c == 'FP':
                        df_m = pd.concat([df_m, df_o], axis=1)
                        df_m = df_m[(df_m.iloc[:, 0] >= soglia_pioggia_modelli) & (df_m.iloc[:, 1] == 0)]
                        df_m = df_m.iloc[:, 0]
                        
                    elif c == 'FN':
                        df_m = pd.concat([df_m, df_o], axis=1)
                        df_m = df_m[(df_m.iloc[:, 0] == 0) & (df_m.iloc[:, 1] >= soglia_pioggia_modelli)]
                        df_m = df_m.iloc[:, 1] # questa volta devo prendere l'osservato
                    
                    diz[f'fold_{k}'][t][m] = np.concatenate((diz[f'fold_{k}'][t][m], df_m.values))
                    
        # # # # # # #
        # # # # # # #
        
        df_media_pdf = pd.DataFrame()
        df_media_cdf = pd.DataFrame()
        
        for k in lista_fold:
            
            for m in diz[f'fold_{k}'][t].keys():
                
                if m == 'obs' and c in ['FN', 'FP']:
                    continue
                
                # ax0.hist(diz[f'fold_{k}'][t][m], bins=lista_bins_pdf, density=True, color=dict_colori[m], histtype='step')
                try:
                    kde = gaussian_kde(diz[f'fold_{k}'][t][m], bw_method=0.1)
                except ValueError:
                    continue # in questo caso il dataset è vuoto
                except np.linalg.LinAlgError:
                    continue # in questo caso "diz[f'fold_{k}'][t][m]" ha solo N valori tutti uguali (ho visto 0.2 dal primo errore)
                    
                if semilogy:
                    ax0.semilogy(lista_bins_pdf, kde.evaluate(lista_bins_pdf), color=dict_colori[m], lw=0.4, ls='--')
                else:
                    ax0.plot(lista_bins_pdf, kde.evaluate(lista_bins_pdf), color=dict_colori[m], lw=0.4, ls='--')
                
                percentili = np.percentile(diz[f'fold_{k}'][t][m], lista_percentili, method='averaged_inverted_cdf')
                ax1.plot(percentili, lista_percentili, color=dict_colori[m], lw=0.4, ls='--')
        
                df_media_pdf[f'{m}_{k}'] = kde.evaluate(lista_bins_pdf)
                df_media_cdf[f'{m}_{k}'] = np.percentile(diz[f'fold_{k}'][t][m], lista_percentili, method='averaged_inverted_cdf')

        for m in diz[f'fold_{k}'][t].keys():
            if m == 'obs' and c in ['FP', 'FN']:
                continue
            
            df_media_pdf[m] = df_media_pdf[[x for x in df_media_pdf.columns if f'{m}_' in x]].mean(axis=1)
            df_media_cdf[m] = df_media_cdf[[x for x in df_media_cdf.columns if f'{m}_' in x]].mean(axis=1)
            
            # if df_media_pdf[m].values.size == 0:
                # continue # è il caso dei modelli per i FN
            
            if semilogy:
                ax0.semilogy(lista_bins_pdf, df_media_pdf[m].values, lw=1.2, color=dict_colori[m], label='MOLOCH' if m == 'MOLOCH_sfc' else m)
            else:
                ax0.plot(lista_bins_pdf, df_media_pdf[m].values, lw=1.2, color=dict_colori[m], label='MOLOCH' if m == 'MOLOCH_sfc' else m)
            
            ax1.plot(df_media_cdf[m].values, lista_percentili, lw=1.2, color=dict_colori[m], label='MOLOCH' if m == 'MOLOCH_sfc' else m)
        
        (titolo := 'Calibrazione') if t == 'calib' else (titolo := 'Regionalizzazione')
        ax0.set_title(f"{titolo}\nPDF", fontsize=9)
        ax0.tick_params(axis='y', labelsize=8)
        ax0.grid(which='major', axis='both', ls='--', lw=0.4)
        ax0.margins(x=0.02)

        if semilogy:
            if soglia_pioggia_modelli == 0.2:
                # ax0.set_ylim(pow(10, -3), pow(10, 0))
                ax0.set_ylim(0.005, pow(10, 0))
            else:
                ax0.set_ylim(pow(10, -4), pow(10, 0)) if c == 'FN' else ax0.set_ylim(pow(10, -6), pow(10, 0))
        else:
            ax0.set_ylim(0, 1) if c in ['FP', 'FN'] else ax0.set_ylim(0, 0.6)
        
        # # # # #
        # # # # #
        
        ax1.set_ylim(0, 105) if lista_percentili[0] == 0 else ax1.set_ylim(lista_percentili[0], 102)
        ax1.set_yticks([0, 25, 50, 80, 90, 100]) if lista_percentili[0] == 0 else ax1.set_yticks(np.arange(lista_percentili[0], 100 + 2, 2))
        ax1.set_xlabel(config_training.get('COMMON', 'colonna_variabile_da_prevedere').split()[-1], fontsize=8)
        ax1.tick_params(axis='y', labelsize=8)
        ax1.tick_params(axis='x', labelsize=8)
        ax1.grid(which='major', axis='both', ls='--', lw=0.4)
        ax1.margins(x=0.02)
        ax1.set_title('CDF', fontsize=9)
    
        # === Questo accrocchio mi serve per avere 'soglia_pioggia_modelli' all'inizio e gli altri interi
        ax1.set_xlim(xlim)
        ax1.set_xticks(xticks)
        ax1.set_xticklabels(ax1.get_xticks().astype(int))
        labels = [item.get_text() for item in ax1.get_xticklabels()]
        labels[0] = str(soglia_pioggia_modelli)
        ax1.set_xticklabels(labels)
        # ===
        
    axs[1, 1].legend(loc='lower right', prop={'size': 8}, ncol=1)
    axs[0, 1].legend(loc='upper right', prop={'size': 8}, ncol=1)
    axs[1, 0].set_ylabel('Percentiles')
    axs[0, 0].set_ylabel('Density')

    plt.savefig(f'{cartella_plot_classificazione}/plot_PDF_CDF_{c}.png', dpi=300, format='png', bbox_inches='tight')
    
    if pop_up_figure:
        plt.show()
    plt.close()

del (k, lista_bins_pdf, fig, axs, ind_t, t, ax0, ax1, diz, s, df_media_pdf, df_media_cdf, m, percentili, kde,
     labels, titolo, c, df_o, df_m, xlim, xticks)

# %%
#  ██████  ███████  ██████  ██████  ███████ ███████ ███████ ██  ██████  ███    ██ ███████ 
#  ██   ██ ██      ██       ██   ██ ██      ██      ██      ██ ██    ██ ████   ██ ██      
#  ██████  █████   ██   ███ ██████  █████   ███████ ███████ ██ ██    ██ ██ ██  ██ █████   
#  ██   ██ ██      ██    ██ ██   ██ ██           ██      ██ ██ ██    ██ ██  ██ ██ ██      
#  ██   ██ ███████  ██████  ██   ██ ███████ ███████ ███████ ██  ██████  ██   ████ ███████

cartella_plot_regressione = f_crea_cartella(f'{cartella_output_plot}/regressione')
indici_reg_da_plotare     = ['nmae', 'nrmse', 'pearson']
indici_reg_percentili_da_plotare = ['mae', 'nmae']
dict_range_indici         = {'mae': (0.0, 7), 'rmse': (0.6, 13), 'nmae': (50, 260), 'nrmse': (50, 260), 'pearson': (0, 1)}
dict_range_indici_percentili = {'mae': (0.0, 6), 'nmae': (20, 350)}
dict_range_ss             = {'mae': (-30, 60), 'rmse': (-30, 60), 'nmae': (-30, 60), 'nrmse': (-30, 60), 'pearson': (-30, 60)}
stazioni_da_plottare      = sorted(list(dict_errori['fold_1']['cla']['calib']['rete']) + list(dict_errori['fold_1']['cla']['regio']['rete']))

# %% Plot degli indici di errore di regressione, stazione per stazione

p = 'reg'

for d in ['NC', 'WCO', 'WCP', 'TP']:
    f_log_ciclo_for([['d = ', d, ['NC', 'WCP', 'WCO', 'TP']]])
    
    df_indici_da_salvare = pd.DataFrame(np.nan, columns=['rete'] + modelli_benchmark, index=[f'{x}_{y}' for x in indici_reg_da_plotare for y in ['calib', 'regio']])
    
    fig, axs = plt.subplots(len(indici_reg_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=True, sharey=False)
    fig.suptitle(f'Indici - Nessun condizionamento - {d}', y=0.92)
    
    for ind_i, i in enumerate(indici_reg_da_plotare):
        
        for ind_t, t in enumerate(['calib', 'regio']):
            
            asse = axs[ind_i, ind_t]
            
            # # # # # # #
            # # # # # # # Creo il DataFrame
            
            df = pd.DataFrame()
            
            for k in lista_fold:
                
                for s in dict_errori[f'fold_{k}'][p][t]['rete'][d].keys():
                    
                    for m in ['rete'] + modelli_benchmark:
                        
                        df.loc[f'{s}_{k}', m] = dict_errori[f'fold_{k}'][p][t][m][d][s].loc[i][0]
                        
            df_media = pd.DataFrame(columns=['rete'] + modelli_benchmark)
            df_sigma = pd.DataFrame(columns=['rete'] + modelli_benchmark)
            
            for s in stazioni_da_plottare:
                
                df_media.loc[s] = df.loc[[x for x in df.index if s in x]].mean()
                df_sigma.loc[s] = df.loc[[x for x in df.index if s in x]].std()
            
            # # # # # # #
            # # # # # # #
            
            for m in ['rete'] + modelli_benchmark:
                asse.fill_between(stazioni_da_plottare, df_media[m] - df_sigma[m], df_media[m] + df_sigma[m], facecolor=dict_colori[m], edgecolor='none', alpha=0.65)
                
            df_media = df_media.rename(columns={'MOLOCH_sfc': 'MOLOCH'}) 
            df_media.columns = [f'{x} ({np.round(df_media[x].mean(), 2)})' for x in df_media.columns]
            df_media.plot(ax=asse, lw=0.6, legend=True, color=[dict_colori[x] for x in ['rete'] + modelli_benchmark])
            
            df_indici_da_salvare.loc[f'{i}_{t}'] = [float(x.split()[1][1:-1]) for x in df_media.columns]
            
            asse.set_xticks(range(len(df_media)))
            asse.tick_params(labelbottom=False, bottom=False)
            asse.tick_params(axis='y', labelsize=7)
            asse.legend(prop={'size': 6}, ncol=2, loc='upper center', columnspacing=0.8)
            asse.margins(x=0.02)
            
            # # # # # # #
            # # # # # # # Aggiustamenti
            
            if ind_i == len(indici_reg_da_plotare) - 1:
                asse.set_xlabel('Stations')
            
            if ind_i == 0:
                asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
            
            if ind_t == 1:
                asse.set_ylabel(f'{i} [%]' if i in ['nmae', 'nrmse'] else i, fontsize=8, weight='bold', labelpad=5)
                # asse.tick_params(labelleft=False, left=True)
            
            if ind_t == 0 and soglia_pioggia_modelli == 0.2:
                for c, v in dict_range_indici.items():
                    if i == c:
                        asse.set_ylim(v)
                        axs[ind_i, ind_t + 1].set_ylim(v)
                        break
                    else:
                        continue
    
    plt.savefig(f'{cartella_plot_regressione}/plot_{p}_errori_stazioni_{d}.png', dpi=300, format='png', bbox_inches='tight')
    df_indici_da_salvare.to_csv(f'{cartella_plot_regressione}/plot_{p}_errori_stazioni_{d}.csv', index=True, header=True, na_rep=np.nan, mode='w')
    
    if pop_up_figure:
        plt.show()
    plt.close()

print()
del (p, df_indici_da_salvare, fig, axs, ind_i, i, ind_t, t, k, df, df_media, df_sigma, d, asse, m, s)

# %% Plot degli Skill Score degli indici di errore di regressione della rete, stazione per stazione

p = 'reg'

for d in ['NC', 'WCO', 'WCP', 'TP']:
    f_log_ciclo_for([['d = ', d, ['NC', 'WCP', 'WCO', 'TP']]])
        
    df_indici_da_salvare = pd.DataFrame(np.nan, columns=modelli_benchmark, index=[f'{x}_{y}' for x in indici_reg_da_plotare for y in ['calib', 'regio']])
    
    fig, axs = plt.subplots(len(indici_reg_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=True, sharey=False)
    fig.suptitle(f'Skill Score [%] - Nessun condizionamento - {d}', y=0.92)
    
    for ind_i, i in enumerate(indici_reg_da_plotare):
        
        for ind_t, t in enumerate(['calib', 'regio']):
            
            asse = axs[ind_i, ind_t]
            
            # # # # # # #
            # # # # # # # Creo il DataFrame
            
            df = pd.DataFrame()
            
            for k in lista_fold:
                
                for s in dict_skill_score[f'fold_{k}'][p][t]['ECMWF'][d].keys():
                    
                    for m in modelli_benchmark:
                        
                        df.loc[f'{s}_{k}', m] = dict_skill_score[f'fold_{k}'][p][t][m][d][s].loc[i][0]
            
            df_media = pd.DataFrame(columns=modelli_benchmark)
            df_sigma = pd.DataFrame(columns=modelli_benchmark)
            
            for s in stazioni_da_plottare:
                
                df_media.loc[s] = df.loc[[x for x in df.index if s in x]].mean()
                df_sigma.loc[s] = df.loc[[x for x in df.index if s in x]].std()
            
            # # # # # # #
            # # # # # # #
            
            for m in modelli_benchmark:
                asse.fill_between(stazioni_da_plottare, df_media[m] - df_sigma[m], df_media[m] + df_sigma[m], facecolor=dict_colori[m], edgecolor='none', alpha=0.65)
    
            df_media = df_media.rename(columns={'MOLOCH_sfc': 'MOLOCH'}) 
            df_media.columns = [f'{x} ({np.round(df_media[x].mean(), 2)})' for x in df_media.columns]
            df_media.plot(ax=asse, lw=0.6, legend=True, color=[dict_colori[x] for x in modelli_benchmark])
            
            df_indici_da_salvare.loc[f'{i}_{t}'] = [float(x.split()[1][1:-1]) for x in df_media.columns]
            
            asse.set_xticks(range(len(df_media)))
            asse.tick_params(labelbottom=False, bottom=False)
            asse.tick_params(axis='y', labelsize=7)
            asse.legend(prop={'size': 6}, ncol=len(modelli_benchmark), loc='upper center', columnspacing=0.8)
            asse.margins(x=0.02)
            
            asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
            
            # # # # # # #
            # # # # # # # Aggiustamenti
            
            if ind_i == len(indici_reg_da_plotare) - 1:
                asse.set_xlabel('Stations')
            
            if ind_i == 0:
                asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
            
            if ind_t == 1:
                asse.set_ylabel(i, fontsize=8, weight='bold', labelpad=5)
                # asse.tick_params(labelleft=False, left=True)
            
            if ind_t == 0 and soglia_pioggia_modelli == 0.2:
                for c, v in dict_range_ss.items():
                    if i == c:
                        asse.set_ylim(v)
                        axs[ind_i, ind_t + 1].set_ylim(v)
                        break
                    else:
                        continue
    
    plt.savefig(f'{cartella_plot_regressione}/plot_{p}_ss_stazioni_{d}.png', dpi=300, format='png', bbox_inches='tight')
    df_indici_da_salvare.to_csv(f'{cartella_plot_regressione}/plot_{p}_ss_stazioni_{d}.csv', index=True, header=True, na_rep=np.nan, mode='w')
    
    if pop_up_figure:
        plt.show()
    plt.close()

print()
del (p, df_indici_da_salvare, fig, axs, ind_i, i, ind_t, t, k, df, df_media, df_sigma, asse, m, s, d)

# %% Plot degli indici di errore di regressione, fold per fold

p = 'reg'

for d in ['NC', 'WCO', 'WCP', 'TP']:
    f_log_ciclo_for([['d = ', d, ['NC', 'WCP', 'WCO', 'TP']]])
    
    fig, axs = plt.subplots(len(indici_reg_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=True, sharey=False)
    fig.suptitle(f'Indici - Nessun condizionamento - {d}', y=0.92)
    
    for ind_i, i in enumerate(indici_reg_da_plotare):
        
        for ind_t, t in enumerate(['calib', 'regio']):
            
            asse = axs[ind_i, ind_t]
            
            # # # # # # #
            # # # # # # # Creo il DataFrame
            
            # In questo caso anche i valori dei modelli deterministici cambiano. Infatti è vero che la previsione sulla singola stazione per
            # il modello deterministico X è sempre la stessa, ma la media degli errori in un gruppo di stazioni può variare perché le stazioni
            # che formano il gruppo cambiano. Quindi per la rete ci sarà una doppia variazione che dipenderà dal modello del fold considerato
            # e dal gruppo di stazioni (di training in questo caso), mentre per i modelli deterministici la variabilità sarà dovuta solo al
            # variare delle stazioni che formano il gruppo di stazioni di training.
            
            df = pd.DataFrame()
            
            for k in lista_fold:
                
                for s in dict_errori[f'fold_{k}'][p][t]['rete'][d].keys():
                    
                    for m in ['rete'] + modelli_benchmark:
                        
                        df.loc[f'{s}_{k}', m] = dict_errori[f'fold_{k}'][p][t][m][d][s].loc[i][0]
            
            df_media = pd.DataFrame(columns=['rete'] + modelli_benchmark)
            df_sigma = pd.DataFrame(columns=['rete'] + modelli_benchmark)
            
            for k in lista_fold:
                
                df_media.loc[k] = df.loc[[x for x in df.index if str(k) in x]].mean()
                df_sigma.loc[k] = df.loc[[x for x in df.index if str(k) in x]].std()
            
            # # # # # # #
            # # # # # # #
            
            sp = 0.15
            dict_trans_m = {'rete': Affine2D().translate(-sp, 0.0) + asse.transData,
                            'MOLOCH_sfc': Affine2D().translate(-sp/3, 0.0) + asse.transData,
                            'ECMWF': Affine2D().translate(sp/3, 0.0) + asse.transData,
                            'BOLAM': Affine2D().translate(sp, 0.0) + asse.transData}
            
            for m in ['rete'] + modelli_benchmark:
                # ----
                # axs[ind_riga, ind_colonna].fill_between(np.arange(1, numero_fold + 1), df_valore[f'{m}_{riga}-sigma'], df_valore[f'{m}_{riga}+sigma'], edgecolor='none', alpha=0.65)
                # axs[ind_riga, ind_colonna].plot(np.arange(1, numero_fold + 1), df_valore[f'{m}_{riga}'], lw=0.6, label=f"{m} ({np.round(df_valore[f'{m}_{riga}'].mean(), 2)})", marker='.')
                
                # ----
                
                asse.errorbar(lista_fold, df_media[m].values, yerr=df_sigma[m].values,
                              marker='.', # '.', 'none'
                              markersize=5,
                              ls='none',
                              lw=0.6,
                              # capsize=4,
                              capthick=1,
                              label=f"{m} ({np.round(np.mean(df_media[m].values), 2)})",
                              transform=dict_trans_m[m],
                              color=dict_colori[m])
                
                ### Tentativo che non funziona dei boxplot
                # bplot = axs[ind_riga, ind_colonna].boxplot(df_valore[f'{m}_{riga}'], patch_artist=True)
                # for patch, color in zip(bplot['boxes'], dict_colori.values()):
                #         patch.set_facecolor(color)
            
            asse.set_xticks(range(len(df_media)))
            asse.tick_params(labelbottom=False, bottom=False)
            asse.tick_params(axis='y', labelsize=7)
            asse.legend(prop={'size': 6.5}, ncol=2, loc='upper center', columnspacing=0.8)
            asse.margins(x=0.05)
    
            # # # # # # #
            # # # # # # # Aggiustamenti
                
            if ind_i == len(indici_reg_da_plotare) - 1:
                asse.set_xlabel('Folds')
                asse.set_xticks(lista_fold)
                asse.tick_params(labelbottom=True, bottom=True)
            
            if ind_i == 0:
                asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
            
            if ind_t == 1:
                asse.set_ylabel(f'{i} [%]' if i in ['nmae', 'nrmse'] else i, fontsize=8, weight='bold', labelpad=5)
                # asse.tick_params(labelleft=False, left=True)
    
            if ind_t == 0 and soglia_pioggia_modelli == 0.2:
                for c, v in dict_range_indici.items():
                    if i == c:
                        asse.set_ylim(v)
                        axs[ind_i, ind_t + 1].set_ylim(v)
                        break
                    else:
                        continue
                
    plt.savefig(f'{cartella_plot_regressione}/plot_{p}_errori_fold_{d}.png', dpi=300, format='png', bbox_inches='tight')
    
    if pop_up_figure:
        plt.show()
    plt.close()
    
del (p, fig, axs, ind_i, i, ind_t, t, k, df, df_media, df_sigma, asse, m, s, sp, dict_trans_m, d)

# %% Plot degli Skill Score degli indici di errore di regressione della rete, fold per fold

p = 'reg'

for d in ['NC', 'WCO', 'WCP', 'TP']:
    f_log_ciclo_for([['d = ', d, ['NC', 'WCP', 'WCO', 'TP']]])
    
    fig, axs = plt.subplots(len(indici_reg_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=True, sharey=False)
    fig.suptitle(f'Skill Score [%] - Nessun condizionamento - {d}', y=0.92)
    
    for ind_i, i in enumerate(indici_reg_da_plotare):
        
        for ind_t, t in enumerate(['calib', 'regio']):
            
            asse = axs[ind_i, ind_t]
            
            # # # # # # #
            # # # # # # # Creo il DataFrame
            
            df = pd.DataFrame()
    
            for k in lista_fold:
                
                for s in dict_errori[f'fold_{k}'][p][t]['ECMWF'][d].keys():
                    
                    for m in modelli_benchmark:
                        
                        df.loc[f'{s}_{k}', m] = dict_skill_score[f'fold_{k}'][p][t][m][d][s].loc[i][0]
            
            df_media = pd.DataFrame(columns=modelli_benchmark)
            df_sigma = pd.DataFrame(columns=modelli_benchmark)
            
            for k in lista_fold:
                
                df_media.loc[k] = df.loc[[x for x in df.index if str(k) in x]].mean()
                df_sigma.loc[k] = df.loc[[x for x in df.index if str(k) in x]].std()
    
            # # # # # # #
            # # # # # # #
            
            sp = 0.15
            dict_trans_m = {'rete': Affine2D().translate(-sp, 0.0) + asse.transData,
                            'MOLOCH_sfc': Affine2D().translate(-sp/3, 0.0) + asse.transData,
                            'ECMWF': Affine2D().translate(sp/3, 0.0) + asse.transData,
                            'BOLAM': Affine2D().translate(sp, 0.0) + asse.transData}
            
            for m in modelli_benchmark:
                asse.errorbar(lista_fold, df_media[m].values, yerr=df_sigma[m].values,
                              marker='.', # '.', 'none'
                              markersize=5,
                              ls='none',
                              lw=0.6,
                              # capsize=4,
                              capthick=1,
                              label=f"{m} ({np.round(np.mean(df_media[m].values), 2)})",
                              transform=dict_trans_m[m],
                              color=dict_colori[m])
                
            asse.set_xticks(range(len(df_media)))
            asse.tick_params(labelbottom=False, bottom=False)
            asse.tick_params(axis='y', labelsize=7)
            asse.legend(prop={'size': 5.8}, ncol=len(modelli_benchmark), loc='upper center', columnspacing=0.8)
            asse.margins(x=0.05)
            
            asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
    
            # # # # # # #
            # # # # # # # Aggiustamenti
                
            if ind_i == len(indici_reg_da_plotare) - 1:
                asse.set_xlabel('Folds')
                asse.set_xticks(lista_fold)
                asse.tick_params(labelbottom=True, bottom=True)
            
            if ind_i == 0:
                asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
            
            if ind_t == 1:
                asse.set_ylabel(i, fontsize=8, weight='bold', labelpad=5)
                # asse.tick_params(labelleft=False, left=True)
    
            if ind_t == 0 and soglia_pioggia_modelli == 0.2:
                for c, v in dict_range_ss.items():
                    if i == c:
                        asse.set_ylim(v)
                        axs[ind_i, ind_t + 1].set_ylim(v)
                        break
                    else:
                        continue
    
    plt.savefig(f'{cartella_plot_regressione}/plot_{p}_ss_fold_{d}.png', dpi=300, format='png', bbox_inches='tight')
    
    if pop_up_figure:
        plt.show()
    plt.close()

del (p, fig, axs, ind_i, i, ind_t, t, k, df, df_media, df_sigma, asse, m, s, sp, dict_trans_m, d)

# %% Plot degli indici di errore dei percentili, stazione per stazione

p = 'reg'
d = 'NC'

df_indici_da_salvare = pd.DataFrame(np.nan, columns=['rete'] + modelli_benchmark, index=[f'{x}_{y}' for x in indici_reg_percentili_da_plotare for y in ['calib', 'regio']])

fig, axs = plt.subplots(len(indici_reg_percentili_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=True, sharey=False)
fig.suptitle(f'Indici percentili - Nessun condizionamento - {d}', y=0.92)

for ind_i, i in enumerate(indici_reg_percentili_da_plotare):
    
    for ind_t, t in enumerate(['calib', 'regio']):
        
        asse = axs[ind_i, ind_t]
        
        # # # # # # #
        # # # # # # # Creo il DataFrame
        
        df = pd.DataFrame()
        
        for k in lista_fold:
            
            for s in dict_errori_percentili[f'fold_{k}'][p][t]['rete'][d].keys():
                
                for m in ['rete'] + modelli_benchmark:
                    df.loc[f'{s}_{k}', m] = dict_errori_percentili[f'fold_{k}'][p][t][m][d][s][i].mean()
                    
        df_media = pd.DataFrame(columns=['rete'] + modelli_benchmark)
        df_sigma = pd.DataFrame(columns=['rete'] + modelli_benchmark)
        
        for s in stazioni_da_plottare:
            
            df_media.loc[s] = df.loc[[x for x in df.index if s in x]].mean()
            df_sigma.loc[s] = df.loc[[x for x in df.index if s in x]].std()
            
        # # # # # # #
        # # # # # # #
    
        for m in ['rete'] + modelli_benchmark:
            asse.fill_between(stazioni_da_plottare, df_media[m] - df_sigma[m], df_media[m] + df_sigma[m], facecolor=dict_colori[m], edgecolor='none', alpha=0.65)
            
        df_media = df_media.rename(columns={'MOLOCH_sfc': 'MOLOCH'}) 
        df_media.columns = [f'{x} ({np.round(df_media[x].mean(), 2)})' for x in df_media.columns]
        df_media.plot(ax=asse, lw=0.6, legend=True, color=[dict_colori[x] for x in ['rete'] + modelli_benchmark])
        
        df_indici_da_salvare.loc[f'{i}_{t}'] = [float(x.split()[1][1:-1]) for x in df_media.columns]
        
        asse.set_xticks(range(len(df_media)))
        asse.tick_params(labelbottom=False, bottom=False)
        asse.tick_params(axis='y', labelsize=8)
        asse.legend(prop={'size': 8}, ncol=2, loc='upper center', columnspacing=0.8)
        asse.margins(x=0.02)
        
        # # # # # # #
        # # # # # # # Aggiustamenti
        
        if ind_i == len(indici_reg_percentili_da_plotare) - 1:
            asse.set_xlabel('Stations', fontsize=9)
        
        if ind_i == 0:
            asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
        
        if ind_t == 1:
            asse.set_ylabel(f'{i} [%]' if i in ['nmae', 'nrmse'] else i, fontsize=10, weight='bold', labelpad=5)
            # asse.tick_params(labelleft=False, left=True)
        
        if ind_t == 0 and soglia_pioggia_modelli == 0.2:
            for c, v in dict_range_indici_percentili.items():
                if i == c:
                    asse.set_ylim(v)
                    axs[ind_i, ind_t + 1].set_ylim(v)
                    break
                else:
                    continue

plt.savefig(f'{cartella_plot_regressione}/plot_{p}_errori_percentili_stazioni_{d}.png', dpi=300, format='png', bbox_inches='tight')
df_indici_da_salvare.to_csv(f'{cartella_plot_regressione}/plot_{p}_errori_percentili_stazioni_{d}.csv', index=True, header=True, na_rep=np.nan, mode='w')

if pop_up_figure:
    plt.show()
plt.close()

del (p, df_indici_da_salvare, fig, axs, ind_i, i, ind_t, t, k, df, df_media, df_sigma, asse, m, s, d)

# %% Plot degli indici di errore dei percentili, fold per fold

p = 'reg'
d = 'NC'

fig, axs = plt.subplots(len(indici_reg_percentili_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=True, sharey=False)
fig.suptitle(f'Indici percentili - Nessun condizionamento - {d}', y=0.92)

for ind_i, i in enumerate(indici_reg_percentili_da_plotare):
    
    for ind_t, t in enumerate(['calib', 'regio']):
        
        asse = axs[ind_i, ind_t]
        
        # # # # # # #
        # # # # # # # Creo il DataFrame
        
        # In questo caso anche i valori dei modelli deterministici cambiano. Infatti è vero che la previsione sulla singola stazione per
        # il modello deterministico X è sempre la stessa, ma la media degli errori in un gruppo di stazioni può variare perché le stazioni
        # che formano il gruppo cambiano. Quindi per la rete ci sarà una doppia variazione che dipenderà dal modello del fold considerato
        # e dal gruppo di stazioni (di training in questo caso), mentre per i modelli deterministici la variabilità sarà dovuta solo al
        # variare delle stazioni che formano il gruppo di stazioni di training.
        
        df = pd.DataFrame()
        
        for k in lista_fold:
            
            for s in dict_errori_percentili[f'fold_{k}'][p][t]['rete'][d].keys():
                
                for m in ['rete'] + modelli_benchmark:
                    
                    df.loc[f'{s}_{k}', m] = dict_errori_percentili[f'fold_{k}'][p][t][m][d][s][i].mean()
        
        df_media = pd.DataFrame(columns=['rete'] + modelli_benchmark)
        df_sigma = pd.DataFrame(columns=['rete'] + modelli_benchmark)
        
        for k in lista_fold:
            
            df_media.loc[k] = df.loc[[x for x in df.index if str(k) in x]].mean()
            df_sigma.loc[k] = df.loc[[x for x in df.index if str(k) in x]].std()
        
        # # # # # # #
        # # # # # # #
        
        sp = 0.15
        dict_trans_m = {'rete': Affine2D().translate(-sp, 0.0) + asse.transData,
                        'MOLOCH_sfc': Affine2D().translate(-sp/3, 0.0) + asse.transData,
                        'ECMWF': Affine2D().translate(sp/3, 0.0) + asse.transData,
                        'BOLAM': Affine2D().translate(sp, 0.0) + asse.transData}
        
        for m in ['rete'] + modelli_benchmark:
            # ----
            # axs[ind_riga, ind_colonna].fill_between(np.arange(1, numero_fold + 1), df_valore[f'{m}_{riga}-sigma'], df_valore[f'{m}_{riga}+sigma'], edgecolor='none', alpha=0.65)
            # axs[ind_riga, ind_colonna].plot(np.arange(1, numero_fold + 1), df_valore[f'{m}_{riga}'], lw=0.6, label=f"{m} ({np.round(df_valore[f'{m}_{riga}'].mean(), 2)})", marker='.')
            
            # ----
            
            asse.errorbar(lista_fold, df_media[m].values, yerr=df_sigma[m].values,
                          marker='.', # '.', 'none'
                          markersize=5,
                          ls='none',
                          lw=0.6,
                          # capsize=4,
                          capthick=1,
                          label=f"{m} ({np.round(np.mean(df_media[m].values), 2)})",
                          transform=dict_trans_m[m],
                          color=dict_colori[m])
            
            ### Tentativo che non funziona dei boxplot
            # bplot = axs[ind_riga, ind_colonna].boxplot(df_valore[f'{m}_{riga}'], patch_artist=True)
            # for patch, color in zip(bplot['boxes'], dict_colori.values()):
            #         patch.set_facecolor(color)
        
        asse.set_xticks(range(len(df_media)))
        asse.tick_params(labelbottom=False, bottom=False)
        asse.tick_params(axis='y', labelsize=8)
        asse.legend(prop={'size': 8}, ncol=2, loc='upper center', columnspacing=0.8)
        asse.margins(x=0.05)

        # # # # # # #
        # # # # # # # Aggiustamenti
            
        if ind_i == len(indici_reg_percentili_da_plotare) - 1:
            asse.set_xlabel('Folds', fontsize=9)
            asse.set_xticks(lista_fold)
            asse.tick_params(labelbottom=True, bottom=True)
        
        if ind_i == 0:
            asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
        
        if ind_t == 1:
            asse.set_ylabel(f'{i} [%]' if i in ['nmae', 'nrmse'] else i, fontsize=10, weight='bold', labelpad=5)
            # asse.tick_params(labelleft=False, left=True)

        if ind_t == 0 and soglia_pioggia_modelli == 0.2:
            for c, v in dict_range_indici_percentili.items():
                if i == c:
                    asse.set_ylim(v)
                    axs[ind_i, ind_t + 1].set_ylim(v)
                    break
                else:
                    continue
            
plt.savefig(f'{cartella_plot_regressione}/plot_{p}_errori_percentili_fold_{d}.png', dpi=300, format='png', bbox_inches='tight')

if pop_up_figure:
    plt.show()
plt.close()
    
del (p, fig, axs, ind_i, i, ind_t, t, k, df, df_media, df_sigma, asse, m, s, sp, dict_trans_m, d)

# %% plot_tn_fp_fn_tp_range
# TODO fai la stessa cosa ma invece di usare i risultati della classificazione, fai i range prendendo la regressione

# %% Plot degli Skill Score degli errori dei percentili della rete, stazione per stazione
# TODO

# %% Plot degli Skill Score degli errori dei percentili della rete, fold per fold
# TODO

# %% Plot degli indici di errore dei percentili, percentile per percentile

if lista_percentili[0] == 0:
    p = 'reg'
    d = 'NC'

    fig, axs = plt.subplots(len(indici_reg_percentili_da_plotare), len(['calib', 'regio']), figsize=(8, 10), sharex=False, sharey=False)
    fig.suptitle(f'Indici percentili - Nessun condizionamento - {d}', y=0.92)

    for ind_i, i in enumerate(indici_reg_percentili_da_plotare):
        
        for ind_t, t in enumerate(['calib', 'regio']):
            f_log_ciclo_for([['i = ', i, indici_reg_percentili_da_plotare],
                             ['t = ', t, ['calib', 'regio']]])
            
            asse = axs[ind_i, ind_t]
            
            # # # # # # #
            # # # # # # # Creo il DataFrame
            
            df = pd.DataFrame()
            
            for k in lista_fold:
                
                for s in dict_errori_percentili[f'fold_{k}'][p][t]['rete'][d].keys():
                    
                    for m in ['rete'] + modelli_benchmark:
                        df_tmp = dict_errori_percentili[f'fold_{k}'][p][t][m][d][s][i]
                        df_tmp.name = f'{s}_{m}_{k}'
                        df = pd.concat([df, df_tmp], axis=1)

            ### Media sulle stazioni
            df_media_s = pd.DataFrame()
            df_sigma_s = pd.DataFrame()

            for m in ['rete'] + modelli_benchmark:

                for k in lista_fold:
                    df_media_s[f'{m}_{k}'] = df[[x for x in df.columns if x.endswith(f'_{m}_{k}')]].mean(axis=1)
                    df_sigma_s[f'{m}_{k}'] = df[[x for x in df.columns if x.endswith(f'_{m}_{k}')]].std(axis=1)

            ### Media sui fold
            df_media_k = pd.DataFrame()
            df_sigma_k = pd.DataFrame()

            for m in ['rete'] + modelli_benchmark:
                df_media_k[m] = df_media_s[[x for x in df_media_s.columns if x.startswith(f'{m}_')]].mean(axis=1)
                df_sigma_k[m] = df_sigma_s[[x for x in df_sigma_s.columns if x.startswith(f'{m}_')]].std(axis=1)
                
            # # # # # # #
            # # # # # # #

            for m in ['rete'] + modelli_benchmark:
                asse.fill_between(lista_percentili, df_media_k[m] - df_sigma_k[m], df_media_k[m] + df_sigma_k[m], facecolor=dict_colori[m], edgecolor='none', alpha=0.65, zorder=2)
                
            df_media_k = df_media_k.rename(columns={'MOLOCH_sfc': 'MOLOCH'}) 
            df_media_k.columns = [f'{x} ({np.round(df_media_k[x].mean(), 2)})' for x in df_media_k.columns]
            df_media_k.plot(ax=asse, lw=0.9, legend=True, color=[dict_colori[x] for x in ['rete'] + modelli_benchmark], zorder=2)
            
            asse.set_xticks(range(len(df_media_k)))
            asse.tick_params(axis='y', labelsize=9)
            
            if ind_i == 0:
                asse.legend(prop={'size': 8}, ncol=1, loc='upper left', columnspacing=0.8)
            else:
                loc = 'upper right' if lista_percentili[0] == 0 else 'upper left'
                asse.legend(prop={'size': 8}, ncol=1, loc=loc, columnspacing=0.8)
                
            asse.margins(x=0.02)
            asse.set_xlim(-2, 102) if lista_percentili[0] == 0 else asse.set_xlim(lista_percentili[0], 100)
            asse.set_xticks([0, 25, 50, 80, 90, 100]) if lista_percentili[0] == 0 else asse.set_xticks(np.arange(lista_percentili[0], 100 + 2, 2))
            # asse.set_xticks(lista_fold)
            asse.tick_params(axis='x', labelsize=9, labelbottom=True, bottom=True)
            asse.grid(which='major', axis='x', ls='--', lw=0.5)
            
            # # # # # # #
            # # # # # # # Aggiustamenti
            
            if ind_i == len(indici_reg_percentili_da_plotare) - 1:
                asse.set_xlabel('Percentiles', fontsize=9)

            if ind_i == 0:
                asse.set_title('Calibrazione' if t == 'calib' else 'Regionalizzazione')
            
            if ind_t == 1:
                asse.set_ylabel(f'{i} [%]' if i in ['nmae', 'nrmse'] else i, fontsize=10, weight='bold', labelpad=5)
                # asse.tick_params(labelleft=False, left=True)
            
            if ind_t == 0 and soglia_pioggia_modelli == 0.2:
                for c, v in {'mae': (0, 10), 'nmae': (0, 700)}.items():
                    if i == c:
                        asse.set_ylim(v)
                        axs[ind_i, ind_t + 1].set_ylim(v)
                        break
                    else:
                        continue

    plt.savefig(f'{cartella_plot_regressione}/plot_{p}_errori_percentili_percentili_{d}.png', dpi=300, format='png', bbox_inches='tight')

    if pop_up_figure:
        plt.show()
    plt.close()

    del (p, fig, axs, ind_i, i, ind_t, t, k, df, df_media_k, df_sigma_k, df_media_s, df_sigma_s, asse, m, s, d, df_tmp, loc)

# %% DIZIONARIO DEGLI ERRORI DI CLASSIFICAZIONE AL VARIARE DELLA SOGLIA DI PIOGGIA DATA DAI PERCENTILI OSSERVATI

dict_errori_cla_percentili = {q: {f'fold_{x}': {'cla': {y: {z: {} for z in ['rete'] + modelli_benchmark} for y in ['calib', 'regio']}} for x in lista_fold} for q in lista_percentili}
# mmm... non so se serve perché credo basti il grafico
# con le barre e gli intervalli di precipitazione, anche
# se quelli non sono riferiti ai percentili ma solo a soglie arbitrarie.

os.system('paplay ./Positive_daniele.ogg')
os.system('paplay ./Positive_daniele.ogg')

print('\n\nDone plot.py')
