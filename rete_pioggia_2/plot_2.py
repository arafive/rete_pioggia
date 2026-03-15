
import os
import time
import pickle
import configparser

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Caradhras/rete_pioggia_2',
    '/run/media/daniele.carnevale/Caradhras/rete_pioggia_2',
    '/project/meteo/DanieleC/rete_pioggia_2'
]

os.chdir([x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0])

from matplotlib import font_manager
font_files = font_manager.findSystemFonts(fontpaths='./Helvetica')
for font_file in font_files:
    font_manager.fontManager.addfont(font_file)
    
plt.rc('font', family='Helvetica', weight='normal', size=8)

from funzioni_2 import f_crea_cartella
from funzioni_2 import f_log_ciclo_for
from funzioni_2 import f_copia_script_originali
from funzioni_2 import f_printa_tempo_trascorso
from funzioni_2 import f_errori_classificazione
from funzioni_2 import f_errori_regressione
from funzioni_2 import f_skill_score

# %%

print('\n=== plot_2.py ===\n')

# ===
# ====== CARICO IL FILE config.ini DI QUESTO SCRIPT DI PLOT

config_plot = configparser.ConfigParser()
config_plot.read('./config_2.ini')

id_modello_trainato = config_plot.get('PLOT', 'id_modello_trainato')
cartella_modello_trainato = f'./training/training_{id_modello_trainato}'
pop_up_figure       = config_plot.getboolean('PLOT', 'pop_up_figure')
modelli_benchmark   = ['ECMWF', 'BOLAM', 'MOLOCH']

del (config_plot)

# ===
# ====== CARICO IL FILE config.ini DELLO SCRIPT DEL TRAINING

config = configparser.ConfigParser()
config.read(f'{cartella_modello_trainato}/config_2.ini')

cartella_feature      = config.get('TRAINING-COMMON', 'cartella_feature')
regione               = config.get('TRAINING-COMMON', 'regione')
anno_di_test          = int(config.get('TRAINING-COMMON', 'anno_di_test'))
cumulata_da_prevedere = config.get('TRAINING-COMMON', 'cumulata_da_prevedere')
forecast_lead_time    = config.get('TRAINING-COMMON', 'forecast_lead_time')
colonna_variabile_da_prevedere = config.get('TRAINING-COMMON', 'colonna_variabile_da_prevedere')
ora_start_forecast    = config.get('PREPROCESSING', 'ora_start_forecast')

dict_stazioni_kfoldate = pickle.load(open(f'{cartella_feature}/dict_stazioni_kfoldate.pkl', 'rb'))

cartella_output_plot = f_crea_cartella(f'./plot/plot_{id_modello_trainato}')
cartella_dati_predict = f'./predict/predict_{id_modello_trainato}'
assert os.path.exists(cartella_dati_predict)
f_copia_script_originali(['./config_2.ini', './plot_2.py', './funzioni_2.py'], cartella_output_plot)

dict_tempi = {
    'regio': pd.date_range('2020-01-01', '2024-01-01', freq=f'{cumulata_da_prevedere}h'),
    'calib': pd.date_range(f'{anno_di_test}-01-01', f'{anno_di_test + 1}-01-01', freq=f'{cumulata_da_prevedere}h'),
    }

fold_da_ciclare  = range(1, int(config.get('TRAINING-COMMON', 'numero_fold')) + 1)
lista_percentili = np.arange(0, 101, 1)
lista_cumulate   = [3, 6, 12, 24]
dict_colori      = {'rete': 'tab:blue', 'MOLOCH': 'tab:orange', 'ECMWF': 'tab:green', 'BOLAM': 'tab:red', 'obs': 'tab:purple'}
dict_indici_ss_reg = {'nmae': 0, 'nrmse': 0, 'pearson': 1}
dict_indici_ss_cla = {'precision[1]': 1, 'recall[1]': 1, 'f1-score[1]': 1, 'precision[0]': 1, 'recall[0]': 1, 'f1-score[0]': 1, 'tss': 1, 'accuracy': 100}

soglia_pioggia_modelli = 0.2

# %% CONCATENAZIONE DEI DICT DEI FOLD

dict_predict = {f'{y}_fold_{x}': {} for y in ['train', 'test'] for x in fold_da_ciclare}

for k in fold_da_ciclare:
    f_log_ciclo_for([['CONCATENAZIONE k = ', k, fold_da_ciclare]])
    dict_tmp = pickle.load(open(f'{cartella_dati_predict}/dict_predict_fold_{k}.pkl', 'rb'))
    dict_predict[f'train_fold_{k}'] = dict_tmp[f'train_fold_{k}']
    dict_predict[f'test_fold_{k}'] = dict_tmp[f'test_fold_{k}'] 

print()
del (k, dict_tmp)

stazioni_da_prevedere = sorted(list(dict_predict['train_fold_1'].keys()) + list(dict_predict['test_fold_1'].keys()))

# %% CORREZIONI --> bachi non visti nel predict_2.py

for k in fold_da_ciclare:
    f_log_ciclo_for([['CORREZIONI k = ', k, fold_da_ciclare]])
    
    for t in ['train', 'test']:
        
        for s in dict_predict[f'{t}_fold_{k}'].keys():
            dict_predict[f'{t}_fold_{k}'][s] = dict_predict[f'{t}_fold_{k}'][s].rename(columns={
                f'{s}_tp{s}_tp6_rete_reg_rete_cla_soglia_reg': f'{s}_tp6_rete_cla_soglia_reg',
                f'{s}_tp{s}_tp12_rete_reg_rete_cla_soglia_reg': f'{s}_tp12_rete_cla_soglia_reg',
                f'{s}_tp{s}_tp24_rete_reg_rete_cla_soglia_reg': f'{s}_tp24_rete_cla_soglia_reg',
                })
            
            try:
                dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp6_rete_cla_soglia'] = dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp6_rete_cla_soglia_reg'].map(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
                dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp12_rete_cla_soglia'] = dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp12_rete_cla_soglia_reg'].map(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
                dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp24_rete_cla_soglia'] = dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp24_rete_cla_soglia_reg'].map(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
            except AttributeError:
                dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp6_rete_cla_soglia'] = dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp6_rete_cla_soglia_reg'].applymap(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
                dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp12_rete_cla_soglia'] = dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp12_rete_cla_soglia_reg'].applymap(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
                dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp24_rete_cla_soglia'] = dict_predict[f'{t}_fold_{k}'][s][f'{s}_tp24_rete_cla_soglia_reg'].applymap(lambda x: 0 if (x <= soglia_pioggia_modelli) else 1).astype(int)
        
            dict_predict[f'{t}_fold_{k}'][s] = dict_predict[f'{t}_fold_{k}'][s].dropna()
            dict_predict[f'{t}_fold_{k}'][s] = dict_predict[f'{t}_fold_{k}'][s].reindex(pd.date_range('2020-01-01', '2024-01-01', freq='3h'), fill_value=np.nan)

print()
del (k, t, s)

# %% DIZIONARIO DELLE PREVISIONI

# def f_dict_previsioni():
"""Struttura:

    fold --> cla, reg --> calib, regio --> cumulate --> obs, rete, rete_grezza, modelli_benchmark --> stazioni
                                                        * solo rete[reg] ha 'rete_grezza'

rete[cla]          --> intendo la previsione con 0/1
rete[reg]          --> intendo la previsione con 0 e al posto di uno la previsione del regressore
rete_grezza['reg'] --> intendo la previsione fatta dal solo regressore su tutti gli istanti

Il 'dict_predict' è quasi il 'dict_previsioni', ma non ha la struttura che gli avevo dato, inoltre adesso ha anche le cumulate
"""

if os.path.exists(f'{cartella_output_plot}/dict_previsioni.pkl'):
    print(f'Carico {cartella_output_plot}/dict_previsioni.pkl')
    dict_previsioni = pickle.load(open(f'{cartella_output_plot}/dict_previsioni.pkl', 'rb'))

else:
    t_inizio = time.time()
    dict_previsioni = {k: {x: {y: {c: {} for c in lista_cumulate} for y in ['calib', 'regio']} for x in ['cla', 'reg']} for k in fold_da_ciclare}
    
    for k in fold_da_ciclare:
        for p in ['cla', 'reg']:
            for t in ['calib', 'regio']:
                for c in lista_cumulate:
                
                    if p == 'cla':
                        dict_previsioni[k][p][t][c] = {x: {} for x in ['obs', 'rete'] + modelli_benchmark}
                    elif p == 'reg':
                        dict_previsioni[k][p][t][c] = {x: {} for x in ['obs', 'rete', 'rete_grezza'] + modelli_benchmark}
    
    # # # # # # # # # #
    # # # # # # # # # #
    
    for k in fold_da_ciclare:
        stazioni_train_fold = dict_stazioni_kfoldate[f'train_fold_{k}']
        stazioni_test_fold = dict_stazioni_kfoldate[f'test_fold_{k}']
        
        df_dove_sono_le_stazioni = pd.concat([pd.DataFrame({'dove': 'train'}, index=stazioni_train_fold), pd.DataFrame({'dove': 'test'}, index=stazioni_test_fold)], axis=0)
        
        f_log_ciclo_for([['dict_previsioni k = ', k, fold_da_ciclare]])
        
        for s in stazioni_da_prevedere:
            
            for p in ['cla', 'reg']:
                
                for t in ['regio', 'calib']:
                    '''
                    Faccio una distinzione tra quali, per il fold selezionato, è corretto fare calibrazione o regionalizzazione.
                    - Solo le stazioni di test hanno la regionalizzazione.
                    - Solo le stazioni di training hanno la calibrazione.
                    '''
                    
                    for c in lista_cumulate:
                        if (t == 'regio' and s in stazioni_test_fold) or (t == 'calib' and s in stazioni_train_fold):
                            sub_dict = dict_predict[f'{df_dove_sono_le_stazioni.loc[s][0]}_fold_{k}']
                            
                            if p == 'cla':
                                for m in ['obs', 'rete'] + modelli_benchmark:
                                    df = pd.DataFrame()
                                    
                                    if m == 'rete':
                                        if c == 3:
                                            df['probabilità'] = sub_dict[s][f'{s}_tp3_rete_cla_prob']
                                        df[m] = sub_dict[s][f'{s}_tp{c}_rete_{p}_soglia']
                                        
                                    elif m == 'obs':
                                        df[m] = sub_dict[s][f'{s}_tp{c}_{p}_obs']
                                        
                                    else:

                                        df[m] = sub_dict[s][f'{s}_tp{c}_{m}_{p}']
                                        
                                    df = df.loc[dict_tempi[t]]
                                    dict_previsioni[k][p][t][c][m][s] = df
                                
                            elif p == 'reg':
                                for m in ['obs', 'rete', 'rete_grezza'] + modelli_benchmark:
                                    df = pd.DataFrame()
                                    
                                    if m == 'rete':
                                        df[m] = sub_dict[s][f'{s}_tp{c}_rete_cla_soglia_{p}']
                                        
                                    elif m == 'rete_grezza':
                                        df[m] = sub_dict[s][f'{s}_tp{c}_rete_{p}']
                                        
                                    elif m == 'obs':
                                        df[m] = sub_dict[s][f'{s}_tp{c}_{p}_obs']
                                        
                                    else:
                                        df[m] = sub_dict[s][f'{s}_tp{c}_{m}_{p}']
                                        
                                    df = df.loc[dict_tempi[t]]
                                    dict_previsioni[k][p][t][c][m][s] = df
    
    ### Faccio in modo che le previsioni e gli osservati, stazione per stazione, siano allineati
    ### Inoltre le previsioni con le cumulate 6, 12 e 24 vanno sfoltite
    print()
    
    for k in fold_da_ciclare:
        for p in ['cla', 'reg']:
            for t in ['regio', 'calib']:
    
                f_log_ciclo_for([['dict_previsioni k = ', k, fold_da_ciclare],
                                 ['p = ', p, ['cla', 'reg']],
                                 ['t = ', t, ['regio', 'calib']]
                                 ])
    
                for c in lista_cumulate:
                    
                    for s in dict_previsioni[k][p][t][c]['rete'].keys():
                        df = pd.DataFrame()
        
                        for m in dict_previsioni[k][p][t][c].keys():
                            df = pd.concat([dict_previsioni[k][p][t][c][m][s], df], axis=1)
                            
                        df = df.dropna()
    
                        for m in dict_previsioni[k][p][t][c].keys():
                            if p == 'cla' and m == 'rete':
                                if c == 3:
                                    dict_previsioni[k][p][t][c]['rete'][s] = df[['probabilità', 'rete']]
                                else:
                                    df_tmp = df['rete'].to_frame()
                                    df_tmp = df_tmp.loc[[x for x in df_tmp.index if x.hour % c == 0]]
                                    dict_previsioni[k][p][t][c]['rete'][s] = df_tmp
    
                            else:
                                df_tmp = df[m].to_frame()
                                if not c == 3:
                                    df_tmp = df_tmp.loc[[x for x in df_tmp.index if x.hour % c == 0]]
                                dict_previsioni[k][p][t][c][m][s] = df_tmp
    
    f_printa_tempo_trascorso(t_inizio, time.time(), nota='dict_previsioni')
    pickle.dump(dict_previsioni, open(f'{cartella_output_plot}/dict_previsioni.pkl', 'wb'))
    print()

# %% DIZIONARIO DEGLI ERRORI

"""Struttura:
    
    fold --> cla --> calib, regio --> cumulate --> rete + modelli_benchmark              -----------------------> stazioni

         --> reg --> calib, regio --> cumulate --> rete, rete_grezza + modelli_benchmark --> NC, WCO, WCP, TP --> stazioni

"""

if os.path.exists(f'{cartella_output_plot}/dict_errori.pkl'):
    print(f'Carico {cartella_output_plot}/dict_errori.pkl')
    dict_errori = pickle.load(open(f'{cartella_output_plot}/dict_errori.pkl', 'rb'))

else:
    t_inizio = time.time()
    dict_errori = {k: {x: {y: {c: {} for c in lista_cumulate} for y in ['calib', 'regio']} for x in ['cla', 'reg']} for k in fold_da_ciclare}
    
    for k in fold_da_ciclare:
        for p in ['cla', 'reg']:
            for t in ['regio', 'calib']:
                for c in lista_cumulate:
                    
                    if p == 'cla':
                        dict_errori[k][p][t][c] = {x: {} for x in ['rete'] + modelli_benchmark}
                    elif p == 'reg':
                        dict_errori[k][p][t][c] = {x: {y: {} for y in ['NC', 'WCO', 'WCP', 'TP']} for x in ['rete', 'rete_grezza'] + modelli_benchmark}
    
    ### Se la calibrazione è fatta sulle stazioni di training, per ogni stazione ci saranno {numero_fold}-1 calibrazioni.
    ### Invece ci sarà sempre un'unica regionalizzazione perché una stazione comparirà solo una volta nel generico fold di test.
    
    for k in fold_da_ciclare:
        
        for p in ['cla', 'reg']:
            f_log_ciclo_for([['dict_errori k = ', k, fold_da_ciclare],
                             ['p = ', p, ['cla', 'reg']]])
            
            for t in ['regio', 'calib']:
                
                for c in lista_cumulate:
                
                    for s in dict_previsioni[k][p][t][c]['rete'].keys():
                        
                        for m in dict_previsioni[k][p][t][c]:
                            
                            if m == 'obs':
                                continue
                            
                            if p == 'cla':
                                df_errori = f_errori_classificazione(dict_previsioni[k][p][t][c]['obs'][s]['obs'],
                                                                     dict_previsioni[k][p][t][c][m][s][m],
                                                                     nome_df=f'errori_tp{c}_{p}_{t}_{m}')
                                
                                dict_errori[k][p][t][c][m][s] = df_errori
                            
                            elif p == 'reg':
                                
                                for d in ['NC', 'WCO', 'WCP', 'TP']:
                                    df_concatenato = pd.concat([dict_previsioni[k][p][t][c][m][s][m], dict_previsioni[k][p][t][c]['obs'][s]['obs']], axis=1)
        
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
                                        df_errori = f_errori_regressione(dict_previsioni[k][p][t][c]['obs'][s]['obs'],
                                                                          dict_previsioni[k][p][t][c][m][s][m],
                                                                          nome_df=f'errori_tp{c}_{p}_{t}_{m}_{d}')
                                    
                                    elif d == 'WCO':
                                        df_WCO = df_concatenato[df_concatenato['obs'] >= soglia_pioggia_modelli]
                                        df_errori = f_errori_regressione(df_WCO['obs'], df_WCO[m], nome_df=f'errori_tp{c}_{p}_{t}_{m}_{d}')
                                    
                                    elif d == 'WCP':
                                        df_WCP = df_concatenato[df_concatenato[m] > 0]
                                        df_errori = f_errori_regressione(df_WCP['obs'], df_WCP[m], nome_df=f'errori_tp{c}_{p}_{t}_{m}_{d}')
                                    
                                    elif d == 'TP':
                                        df_TP = df_concatenato[(df_concatenato[m] >= soglia_pioggia_modelli) & (df_concatenato['obs'] >= soglia_pioggia_modelli)]
                                        df_errori = f_errori_regressione(df_TP['obs'], df_TP[m], nome_df=f'errori_tp{c}_{p}_{t}_{m}_{d}')
                                        
                                    dict_errori[k][p][t][c][m][d][s] = df_errori
                                    
                                    if soglia_pioggia_modelli == 0.2:
                                        assert df_errori.loc['pearson'][0] != 0
                                        
                                    # i "RuntimeWarning: invalid value encountered in scalar divide" capitano
                                    # perché le serie passate alla funzione degli errori sono vuote.
                        
    f_printa_tempo_trascorso(t_inizio, time.time(), nota='dict_errori')
    pickle.dump(dict_errori, open(f'{cartella_output_plot}/dict_errori.pkl', 'wb'))
    print()

# %% DIZIONARIO DEGLI SKILL SCORE

"""Struttura:
    
    fold --> cla --> calib, regio --> cumulate --> modelli_benchmark               -----------------------> stazioni

         --> reg --> calib, regio --> cumulate --> rete_grezza + modelli_benchmark --> NC, WCO, WCP, TP --> stazioni
                      
"""

if os.path.exists(f'{cartella_output_plot}/dict_skill_score.pkl'):
    print(f'Carico {cartella_output_plot}/dict_skill_score.pkl')
    dict_skill_score = pickle.load(open(f'{cartella_output_plot}/dict_skill_score.pkl', 'rb'))

else:
    t_inizio = time.time()
    dict_skill_score = {k: {x: {y: {c: {} for c in lista_cumulate} for y in ['calib', 'regio']} for x in ['cla', 'reg']} for k in fold_da_ciclare}
    
    for k in fold_da_ciclare:
        for p in ['cla', 'reg']:
            for t in ['regio', 'calib']:
                for c in lista_cumulate:
                    
                    if p == 'cla':
                        dict_skill_score[k][p][t][c] = {x: {} for x in ['rete'] + modelli_benchmark}
                    elif p == 'reg':
                        dict_skill_score[k][p][t][c] = {x: {y: {} for y in ['NC', 'WCO', 'WCP', 'TP']} for x in ['rete', 'rete_grezza'] + modelli_benchmark}

    for k in fold_da_ciclare:
        f_log_ciclo_for([['dict_skill_score k = ', k, fold_da_ciclare]])
        
        for p in ['cla', 'reg']:
            
            for t in ['calib', 'regio']:
                                
                for c in lista_cumulate:
                    
                    for m in dict_errori[k][p][t][c].keys():
                        
                        if m == 'rete':
                            continue
        
                        if p == 'cla':
                            for s in dict_errori[k][p][t][c]['rete'].keys():
        
                                df_skill_score = pd.DataFrame(columns=[f'ss_tp{c}_{p}_{t}_{s}'])
                                
                                for nome_indice, indice_ottimale in dict_indici_ss_cla.items():
                                    df_skill_score.loc[nome_indice] = f_skill_score(dict_errori[k][p][t][c]['rete'][s].loc[nome_indice][0],
                                                                                    dict_errori[k][p][t][c][m][s].loc[nome_indice][0],
                                                                                    indice_ottimale)
                                    
                                dict_skill_score[k][p][t][c][m][s] = df_skill_score
                                
                        elif p == 'reg':
                            for d in ['NC', 'WCO', 'WCP', 'TP']:
                                
                                for s in dict_errori[k][p][t][c]['rete'][d].keys():
                                
                                    df_skill_score = pd.DataFrame(columns=[f'ss_tp{c}_{p}_{t}_{d}_{s}'])
                                    
                                    for nome_indice, indice_ottimale in dict_indici_ss_reg.items():
                                        df_skill_score.loc[nome_indice] = f_skill_score(dict_errori[k][p][t][c]['rete'][d][s].loc[nome_indice][0],
                                                                                        dict_errori[k][p][t][c][m][d][s].loc[nome_indice][0],
                                                                                        indice_ottimale)
                                        
                                    dict_skill_score[k][p][t][c][m][d][s] = df_skill_score
    
    f_printa_tempo_trascorso(t_inizio, time.time(), nota='dict_skill_score')
    pickle.dump(dict_skill_score, open(f'{cartella_output_plot}/dict_skill_score.pkl', 'wb'))
    print()

# sss
if not os.uname()[1][:-2] == 'miniera':
    
# %% PLOT ON-THE-FLY - ERRORI DI CLASSIFICAZIONE
    
    lista_modelli = ['rete'] + modelli_benchmark
    lista_indici = ['precision[1]', 'recall[1]', 'f1-score[1]']
    # lista_indici = ['f1-score[1]']
    
    t = 'calib'
    c = 3
    
    df = pd.DataFrame()
    
    for k in fold_da_ciclare:
        df_k = pd.DataFrame(index=df.index)
        df_k.index = list(dict_errori[k]['cla'][t][c]['ECMWF'].keys())
    
        for m in lista_modelli:
            f_log_ciclo_for([['Fold = ', k, fold_da_ciclare], ['Modello = ', m, lista_modelli]])
            
            for s in df_k.index:
                df_dict = dict_errori[k]['cla'][t][c][m][s].loc[lista_indici]
                df_k.loc[s, [f'{x}_{m}_{k}' for x in lista_indici]] = df_dict.values.squeeze()
                
        df = pd.concat([df, df_k], axis=1)
        
    df_media = pd.DataFrame()
    
    for i in lista_indici:
        for m in lista_modelli:
            
            df_tmp = df[[x for x in df.columns if i in x and m in x]]
            df_tmp = df_tmp.mean(axis=1)
            df_tmp.name = f'{i}_{m}'
            df_media = pd.concat([df_media, df_tmp], axis=1)
    
    for i in lista_indici:
        df_indice = df_media[[x for x in df_media.columns if i in x]]
        df_indice.columns = [x.replace(f'{i}_', '') for x in df_indice.columns]
        df_indice.columns = [f'{x} ({np.round(df_indice[x].mean(), 2)})' for x in df_indice.columns]
        df_indice.plot(color=[dict_colori[x] for x in lista_modelli], lw=1, figsize=(8, 4))
        
        plt.legend(prop={'size': 7}, ncol=2, loc='lower right', columnspacing=0.8)
        plt.title(f"{i}\nmedia sui fold,     cla,     {t},     tp{c},     codice {id_modello_trainato},     modelli nel training: {config.get('TRAINING-COMMON', 'sub_cartella_modelli')}", loc='left', fontsize=8)
        plt.tick_params(labelbottom=False, bottom=False)
        plt.margins(x=0.02)
        
        plt.savefig(f'{cartella_output_plot}/{i}_{t}_tp{c}.png', dpi=300, format='png', bbox_inches='tight')
        plt.show()
        plt.close()
    
# %% PLOT ON-THE-FLY - SKILL SCORE DI CLASSIFICAZIONE
    
    lista_indici = ['precision[1]', 'recall[1]', 'f1-score[1]']
    # lista_indici = ['f1-score[1]']
    
    t = 'calib'
    c = 3
    
    df = pd.DataFrame()
    
    for k in fold_da_ciclare:
        df_k = pd.DataFrame(index=df.index)
        df_k.index = list(dict_skill_score[k]['cla'][t][c]['ECMWF'].keys())
    
        for m in modelli_benchmark:
            f_log_ciclo_for([['Fold = ', k, fold_da_ciclare], ['Modello = ', m, modelli_benchmark]])
            
            for s in df_k.index:
                df_dict = dict_skill_score[k]['cla'][t][c][m][s].loc[lista_indici]
                df_k.loc[s, [f'{x}_{m}_{k}' for x in lista_indici]] = df_dict.values.squeeze()
                
        df = pd.concat([df, df_k], axis=1)
        
    df_media = pd.DataFrame()
    
    for i in lista_indici:
        for m in modelli_benchmark:
            
            df_tmp = df[[x for x in df.columns if i in x and m in x]]
            df_tmp = df_tmp.mean(axis=1)
            df_tmp.name = f'{i}_{m}'
            df_media = pd.concat([df_media, df_tmp], axis=1)
    
    for i in lista_indici:
        df_indice = df_media[[x for x in df_media.columns if i in x]]
        df_indice.columns = [x.replace(f'{i}_', '') for x in df_indice.columns]
        df_indice.columns = [f'{x} ({np.round(df_indice[x].mean(), 2)})' for x in df_indice.columns]
        df_indice.plot(color=[dict_colori[x] for x in modelli_benchmark], lw=1, figsize=(8, 4))
        
        plt.legend(prop={'size': 7}, ncol=2, loc='lower right', columnspacing=0.8)    
        plt.title(f"SS {i}\nmedia sui fold,     cla,     {t},     tp{c},     codice {id_modello_trainato},     modelli nel training: {config.get('TRAINING-COMMON', 'sub_cartella_modelli')}", loc='left', fontsize=8)
        plt.tick_params(labelbottom=False, bottom=False)
        plt.margins(x=0.02)
        plt.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-10)
        
        plt.savefig(f'{cartella_output_plot}/ss_{i}_{t}_tp{c}.png', dpi=300, format='png', bbox_inches='tight')
        plt.show()
        plt.close()
    
    # %% PLOT ON-THE-FLY - ERRORI DI REGRESSIONE
    
    lista_modelli = ['rete'] + modelli_benchmark
    lista_indici = ['nmae', 'nrmse', 'pearson']
    # lista_indici = ['nmae']
    
    t = 'calib'
    w = 'WCO' # NC, WCO, WCP, TP
    c = 3
        
    df = pd.DataFrame()
    
    for k in fold_da_ciclare:
        df_k = pd.DataFrame(index=df.index)
        df_k.index = list(dict_errori[k]['reg'][t][c]['ECMWF'][w].keys())
    
        for m in lista_modelli:
            f_log_ciclo_for([['Fold = ', k, fold_da_ciclare], ['Modello = ', m, lista_modelli]])
            
            for s in df_k.index:
                df_dict = dict_errori[k]['reg'][t][c][m][w][s].loc[lista_indici]
                df_k.loc[s, [f'{x}_{m}_{k}' for x in lista_indici]] = df_dict.values.squeeze()
                
        df = pd.concat([df, df_k], axis=1)
        
    df_media = pd.DataFrame()
    
    for i in lista_indici:
        for m in lista_modelli:
            
            df_tmp = df[[x for x in df.columns if i in x and m in x]]
            df_tmp = df_tmp.mean(axis=1)
            df_tmp.name = f'{i}_{m}'
            df_media = pd.concat([df_media, df_tmp], axis=1)
    
    for i in lista_indici:
        df_indice = df_media[[x for x in df_media.columns if i in x]]
        df_indice.columns = [x.replace(f'{i}_', '') for x in df_indice.columns]
        df_indice.columns = [f'{x} ({np.round(df_indice[x].mean(), 2)})' for x in df_indice.columns]
        df_indice.plot(color=[dict_colori[x] for x in lista_modelli], lw=1, figsize=(8, 4))
        
        plt.legend(prop={'size': 7}, ncol=2, loc='lower right', columnspacing=0.8)    
        plt.title(f"{i}\nmedia sui fold,     reg,     {t},     tp{c},     codice {id_modello_trainato},     modelli nel training: {config.get('TRAINING-COMMON', 'sub_cartella_modelli')}", loc='left', fontsize=8)
        plt.tick_params(labelbottom=False, bottom=False)
        plt.margins(x=0.02)
        
        plt.savefig(f'{cartella_output_plot}/{i}_{t}_{w}_tp{c}.png', dpi=300, format='png', bbox_inches='tight')
        plt.show()
        plt.close()
    
    # %% PLOT ON-THE-FLY - SKILL SCORE DI REGRESSIONE
            
    lista_indici = ['nmae', 'nrmse', 'pearson']
    # lista_indici = ['nmae']
    
    t = 'calib'
    w = 'WCO' # NC, WCO, WCP, TP
    c = 3
    
    df = pd.DataFrame()
    
    for k in fold_da_ciclare:
        df_k = pd.DataFrame(index=df.index)
        df_k.index = list(dict_skill_score[k]['reg'][t][c]['ECMWF'][w].keys())
    
        for m in modelli_benchmark:
            f_log_ciclo_for([['Fold = ', k, fold_da_ciclare], ['Modello = ', m, modelli_benchmark]])
            
            for s in df_k.index:
                df_dict = dict_skill_score[k]['reg'][t][c][m][w][s].loc[lista_indici]
                df_k.loc[s, [f'{x}_{m}_{k}' for x in lista_indici]] = df_dict.values.squeeze()
                
        df = pd.concat([df, df_k], axis=1)
        
    df_media = pd.DataFrame()
    
    for i in lista_indici:
        for m in modelli_benchmark:
            
            df_tmp = df[[x for x in df.columns if i in x and m in x]]
            df_tmp = df_tmp.mean(axis=1)
            df_tmp.name = f'{i}_{m}'
            df_media = pd.concat([df_media, df_tmp], axis=1)
    
    for i in lista_indici:
        df_indice = df_media[[x for x in df_media.columns if i in x]]
        df_indice.columns = [x.replace(f'{i}_', '') for x in df_indice.columns]
        df_indice.columns = [f'{x} ({np.round(df_indice[x].mean(), 2)})' for x in df_indice.columns]
        df_indice.plot(color=[dict_colori[x] for x in modelli_benchmark], lw=1, figsize=(8, 4))
        
        plt.legend(prop={'size': 7}, ncol=2, loc='lower right', columnspacing=0.8)    
        plt.title(f"SS {i}\nmedia sui fold,     reg,     {t},     tp{c},     codice {id_modello_trainato},     modelli nel training: {config.get('TRAINING-COMMON', 'sub_cartella_modelli')}", loc='left', fontsize=8)
        plt.tick_params(labelbottom=False, bottom=False)
        plt.margins(x=0.02)
        plt.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-10)
        
        plt.savefig(f'{cartella_output_plot}/ss_{i}_{t}_{w}_tp{c}.png', dpi=300, format='png', bbox_inches='tight')
        plt.show()
        plt.close()
    
    # os.system('paplay ./Positive_daniele.ogg')

print('\n\nDone plot_2.py')
