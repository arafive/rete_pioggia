"""Script dei plot."""

import os
import copy
import pickle
import configparser
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import root_mean_squared_error
from scipy.stats import pearsonr

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/test/rete_pioggia',
    '/run/media/daniele.carnevale/Daniele2TB/test/rete_pioggia',
    '/project/meteo/DanieleC/rete_pioggia'
]

os.chdir([x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0])
del (lista_possibili_cartelle_lavoro)

from matplotlib import font_manager
font_files = font_manager.findSystemFonts(fontpaths='./Helvetica')
for font_file in font_files:
    font_manager.fontManager.addfont(font_file)

plt.rc('font', family='Helvetica', weight='normal', size=8)
plt.rc('axes', unicode_minus=False)

logging.getLogger('matplotlib').setLevel(logging.WARNING)

from funzioni import f_logger
from funzioni import f_crea_cartella
from funzioni import f_copia_script_originali
from funzioni import f_log_ciclo_for
from funzioni import f_errori_classificazione
from funzioni import f_errori_regressione
from funzioni import f_skill_score

#%%
print(r"""
        _       _
       | |     | |
  _ __ | | ___ | |_       _ __  _   _
 | '_ \| |/ _ \| __|     | '_ \| | | |
 | |_) | | (_) | |_   _  | |_) | |_| |
 | .__/|_|\___/ \__| (_) | .__/ \__, |
 | |                     | |     __/ |
 |_|                     |_|    |___/

""")

logger = f_logger('INFO')

logger.debug('CARICO IL FILE config.ini DI QUESTO SCRIPT DI PLOT')

config_plot = configparser.ConfigParser()
config_plot.read('./config.ini')

### Devo ridefinirlo adesso che ho importato il config altrimenti non potrei usare i primi messaggi di info e debug sopra
logger = f_logger(config_plot.get('COMMON', 'livello_minimo_logging'))

lista_id = sorted([x.split('_')[1] for x in os.listdir('./predict')])
for id_modello_trainato in lista_id:
        
    # id_modello_trainato = config_plot.get('PLOT', 'id_modello_trainato')
    cartella_modello_trainato = f'./training/training_{id_modello_trainato}'
    cartella_dati_predict = f'./predict/predict_{id_modello_trainato}'
    assert os.path.exists(cartella_dati_predict)
    pop_up_figure = config_plot.getboolean('PLOT', 'pop_up_figure')
    soglia_pioggia_modelli = float(config_plot.get('PLOT', 'soglia_pioggia_modelli'))
    
    logger.debug('CARICO IL FILE config.ini DELLO SCRIPT DEL TRAINING')
    
    config = configparser.ConfigParser()
    config.read(f'{cartella_modello_trainato}/config.ini')
    
    cartella_feature      = config.get('TRAINING-COMMON', 'cartella_feature')
    regione               = 'Liguria'
    anno_di_test          = int(cartella_feature.split('anno_test_')[1][0:4])
    cumulata_da_prevedere = '3h'
    forecast_lead_time    = cartella_feature.split('/')[3]
    colonna_variabile_da_prevedere = 'Precipitazione [mm/3h]'
    ora_start_forecast    = '00'
    
    dict_stazioni_kfoldate = pickle.load(open(f'{cartella_feature}/dict_stazioni_kfoldate.pkl', 'rb'))
    
    cartella_output_plot = f_crea_cartella(f'./plot/plot_{id_modello_trainato}')
    f_copia_script_originali(['./config.ini', './plot.py', './funzioni.py'], cartella_output_plot)
    
    cartella_plot_cla = f_crea_cartella(f'{cartella_output_plot}/classificazione')
    cartella_plot_reg = f_crea_cartella(f'{cartella_output_plot}/regressione')
    
    dict_tempi = {
        'regio': pd.date_range('2020-01-01', '2025-01-01', freq=cumulata_da_prevedere),
        'calib': pd.date_range(f'{anno_di_test}-01-01', f'{anno_di_test + 1}-01-01', freq=cumulata_da_prevedere),
    }
    
    fold_da_ciclare        = range(1, int(int(cartella_feature.split('k_')[1][0:1])) + 1)
    lista_percentili       = np.arange(0, 101, 1)
    # lista_cumulate         = [3, 6, 12, 24]
    modelli                = ['rete', 'ECMWF', 'BOLAM', 'MOLOCH']
    modelli_benchmark      = ['ECMWF', 'BOLAM', 'MOLOCH']
    dict_colori            = {'rete': 'tab:blue', 'MOLOCH': 'tab:orange', 'ECMWF': 'tab:green', 'BOLAM': 'tab:red', 'obs': 'tab:purple'}
    dict_indici_ss_reg     = {'mae': 0, 'rmse': 0, 'nmae': 0, 'nrmse': 0, 'pearson': 1}
    dict_indici_lim_reg    = {'mae': (0, 8), 'rmse': (1, 15), 'nmae': (50, 120), 'nrmse': (50, 100), 'pearson': (0.1, 0.8)}
    dict_indici_lim_cla    = {'precision[1]': (0.2, 0.9), 'recall[1]': (0.3, 0.95), 'f1-score[1]': (0.3, 0.8)}
    dict_indici_lim_ss_cla = {'precision[1]': (-10, 70), 'recall[1]': (-100, 70), 'f1-score[1]': (-20, 50)}
    dict_indici_lim_ss_reg = {'mae': (-100, 50), 'rmse': (-100, 50), 'nmae': (-100, 50), 'nrmse': (-100, 50), 'pearson': (-100, 50)}
    dict_indici_ss_cla     = {'precision[1]': 1, 'recall[1]': 1, 'f1-score[1]': 1}
    dict_str_calib_regio   = {'calib': 'Calibrazione', 'regio': 'Regionalizzazione'}
    condizionamenti_reg    = ['nessun_condizionamento', 'wet_condition_osservate', 'wet_condition_previste', 'true_positive']
    
    ###################
    ###################
    
    logger.info('CONCATENAZIONE DEI DICT DEI FOLD')
    
    dict_predict = {f'{y}_fold_{x}': {} for y in ['train', 'test'] for x in fold_da_ciclare}
    
    for k in fold_da_ciclare:
        f_log_ciclo_for([['Concatenazione k = ', k, fold_da_ciclare]])
        dict_tmp = pickle.load(open(f'{cartella_dati_predict}/dict_predict_fold_{k}.pkl', 'rb'))
        dict_predict[f'train_fold_{k}'] = dict_tmp[f'train_fold_{k}']
        dict_predict[f'test_fold_{k}'] = dict_tmp[f'test_fold_{k}']
    
    del (k, dict_tmp)
    
    stazioni_da_prevedere = sorted(list(dict_predict['train_fold_1'].keys()) + list(dict_predict['test_fold_1'].keys()))
    
    # %% Controllo su una stazione specifica
    
    s = 'CFUNZ'
    
    df = pd.DataFrame()
    a = dict_predict['train_fold_1'][s][[f'{s}_tp3_reg_obs', f'{s}_tp3_rete_cla_soglia_reg', f'{s}_tp3_ECMWF_reg', f'{s}_tp3_MOLOCH_reg', f'{s}_tp3_BOLAM_reg']]
    b = dict_predict['train_fold_1'][s][[f'{s}_tp3_cla_obs', f'{s}_tp3_rete_cla_soglia', f'{s}_tp3_ECMWF_cla', f'{s}_tp3_MOLOCH_cla', f'{s}_tp3_BOLAM_cla']]
    
    df['obs'] = a[f'{s}_tp3_reg_obs']
    df['rete'] = a[f'{s}_tp3_rete_cla_soglia_reg']
    df['ecita'] = a[f'{s}_tp3_ECMWF_reg']
    df['moloch'] = a[f'{s}_tp3_MOLOCH_reg']
    df['bolam'] = a[f'{s}_tp3_BOLAM_reg']
    
    # df.plot()
    # plt.show()
    
    # %% Errori di precision, recall e f1-score
    #  ___                 _      _ _                   _    _                              _ _          __ _
    # | __|_ _ _ _ ___ _ _(_)  __| (_)  _ __ _ _ ___ __(_)__(_)___ _ _      _ _ ___ __ __ _| | |  ___   / _/ |___ ___ __ ___ _ _ ___
    # | _|| '_| '_/ _ \ '_| | / _` | | | '_ \ '_/ -_) _| (_-< / _ \ ' \ _  | '_/ -_) _/ _` | | | / -_) |  _| |___(_-</ _/ _ \ '_/ -_)
    # |___|_| |_| \___/_| |_| \__,_|_| | .__/_| \___\__|_/__/_\___/_||_( ) |_| \___\__\__,_|_|_| \___| |_| |_|   /__/\__\___/_| \___|
    #                                  |_|                             |/
    
    dict_errori_cla = {
        x: {
            'calib': pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in stazioni_da_prevedere for y in fold_da_ciclare], columns=modelli),
            'regio': pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in stazioni_da_prevedere for y in fold_da_ciclare], columns=modelli)
        } for x in dict_indici_ss_cla.keys()
    }
    
    for k in fold_da_ciclare:
        f_log_ciclo_for([['f_dict_errori_cla · Fold ', k, fold_da_ciclare]])
    
        diz_train = dict_predict[f'train_fold_{k}']
        diz_test  = dict_predict[f'test_fold_{k}']
    
        for s in stazioni_da_prevedere:
            if s in diz_train.keys():
                c = 'calib'
                df_k_s = diz_train[s].loc[dict_tempi[c]].dropna()
            else:
                c = 'regio'
                df_k_s = diz_test[s].loc[dict_tempi[c]].dropna()
    
            df_errori_m = pd.DataFrame()
    
            for m in modelli:
    
                obs = df_k_s[f'{s}_tp3_cla_obs']
                if m == 'rete':
                    prev = df_k_s[f'{s}_tp3_{m}_cla_soglia']
                else:
                    prev = df_k_s[f'{s}_tp3_{m}_cla']
    
                #  __  __     _           _       _
                # |  \/  |___| |_ ___  __| |___  / |
                # | |\/| / -_)  _/ _ \/ _` / _ \ | |
                # |_|  |_\___|\__\___/\__,_\___/ |_|
    
                df_errori_cla_m1 = f_errori_classificazione(obs, prev, nome_df=m).loc[dict_indici_ss_cla.keys()]
    
                #  __  __     _           _       ___
                # |  \/  |___| |_ ___  __| |___  |_  )
                # | |\/| / -_)  _/ _ \/ _` / _ \  / /
                # |_|  |_\___|\__\___/\__,_\___/ /___|
    
                df_errori_cla_m2 = pd.DataFrame(columns=[m])
                df_errori_cla_m2.loc['precision[1]'] = precision_score(obs, prev, zero_division=0)
                df_errori_cla_m2.loc['recall[1]'] = recall_score(obs, prev, zero_division=0)
                df_errori_cla_m2.loc['f1-score[1]'] = f1_score(obs, prev, zero_division=0)
    
                assert np.isclose(df_errori_cla_m1.values, df_errori_cla_m2.values, atol=0.0001).all()
    
                for i in dict_indici_ss_cla.keys():
                    valore_indice = np.round(float(df_errori_cla_m1.loc[i].iloc[0]), 3)
                    dict_errori_cla[i][c].loc[f'{s}_{k}', m] = valore_indice
    
                ### L'ho definito ma non so cosa farci...
                # df_errori_m = pd.concat([df_errori_m, df_errori_cla_m1], axis=1)
    
    
    for i in dict_indici_ss_cla.keys():
        dict_errori_cla[i]['calib'] = dict_errori_cla[i]['calib'].dropna()
        dict_errori_cla[i]['regio'] = dict_errori_cla[i]['regio'].dropna()
    
    del (k, s, c, m, i, diz_train, diz_test, df_k_s, df_errori_cla_m1, df_errori_cla_m2, obs, prev, valore_indice)
    
    # %% Errori di precision, recall e f1-score - Stazioni
    #  ___                 _      _ _                   _    _                              _ _          __ _                                ___ _           _          _
    # | __|_ _ _ _ ___ _ _(_)  __| (_)  _ __ _ _ ___ __(_)__(_)___ _ _      _ _ ___ __ __ _| | |  ___   / _/ |___ ___ __ ___ _ _ ___   ___  / __| |_ __ _ __(_)___ _ _ (_)
    # | _|| '_| '_/ _ \ '_| | / _` | | | '_ \ '_/ -_) _| (_-< / _ \ ' \ _  | '_/ -_) _/ _` | | | / -_) |  _| |___(_-</ _/ _ \ '_/ -_) |___| \__ \  _/ _` |_ / / _ \ ' \| |
    # |___|_| |_| \___/_| |_| \__,_|_| | .__/_| \___\__|_/__/_\___/_||_( ) |_| \___\__\__,_|_|_| \___| |_| |_|   /__/\__\___/_| \___|       |___/\__\__,_/__|_\___/_||_|_|
    #                                  |_|                             |/
    
    df_riassunto_dict_errori_cla_stazioni_medie = pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in list(dict_indici_ss_cla.keys()) for y in ['calib', 'regio']], columns=modelli)
    
    for j in dict_indici_ss_cla.keys():
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=False, sharey=True)
    
        plt.suptitle(f'{j}    {id_modello_trainato}')
    
        df = copy.copy(dict_errori_cla[j]['calib'])
        df_calib = pd.DataFrame(np.nan, index=stazioni_da_prevedere, columns=[f'{x}_{y}' for x in modelli for y in ['media', '1Q', '3Q']])
    
        for s in stazioni_da_prevedere:
            df_tmp = df.loc[[x for x in df.index if s in x]]
            df_quantili = df_tmp.quantile([0.25, 0.75], interpolation='averaged_inverted_cdf')
            df_media = df_tmp.mean()
    
            for m in modelli:
                df_calib.loc[s, f'{m}_media'] = df_media.loc[m]
                df_calib.loc[s, f'{m}_1Q'] = df_quantili.loc[0.25, m]
                df_calib.loc[s, f'{m}_3Q'] = df_quantili.loc[0.75, m]
    
        del (df)
    
        df_calib = df_calib[[x for x in df_calib.columns if 'rete' in x] + [f'{x}_media' for x in modelli_benchmark]]
        df_calib.columns = [x.split('_')[0] if 'media' in x else x for x in df_calib.columns]
    
        df_modelli = df_calib[modelli]
        df_modelli = df_modelli.sort_index()
        df_modelli.columns = [f'{x} ({np.round(y, 2)})' for x, y in zip(df_modelli.columns, df_modelli.mean())]
    
        df_riassunto_dict_errori_cla_stazioni_medie.loc[f'{j}_calib'] = df_modelli.mean().values
    
        asse = axs[0]
    
        df_modelli.plot(ax=asse, color=[dict_colori[x] for x in modelli], lw=1)
        asse.fill_between(stazioni_da_prevedere, df_calib['rete_1Q'], df_calib['rete_3Q'], facecolor=dict_colori['rete'], edgecolor='none', alpha=0.65)
    
        asse.set_title('media sui fold, rete con 1Q e 3Q shaded', loc='left', fontsize=8)
        asse.set_title('Calibrazione', loc='right', fontsize=8)
        asse.set_xlabel('Stazioni', fontsize=8)
        asse.set_ylim(dict_indici_lim_cla[j])
        asse.set_yticks(np.arange(dict_indici_lim_cla[j][0], dict_indici_lim_cla[j][1] + 0.05, 0.05))
        asse.grid(which='major', axis='y', ls='--', lw=0.3)
        asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
        asse.tick_params(labelbottom=False, bottom=False)
        asse.margins(x=0.02)
    
        ### ### ### ### ### ### ### ### ###
    
        df_regio = copy.copy(dict_errori_cla[j]['regio'])
        df_regio.index = [x.split('_')[0] for x in df_regio.index]
        df_regio = df_regio.sort_index()
        df_regio.columns = [f'{x} ({np.round(y, 2)})' for x, y in zip(df_regio.columns, df_regio.mean())]
    
        df_riassunto_dict_errori_cla_stazioni_medie.loc[f'{j}_regio'] = df_regio.mean().values
    
        asse = axs[1]
    
        df_regio.plot(ax=asse, color=[dict_colori[x] for x in modelli], lw=1)
    
        asse.set_title('Regionalizzazione', loc='right', fontsize=8)
        asse.set_xlabel('Stazioni', fontsize=8)
        asse.grid(which='major', axis='y', ls='--', lw=0.3)
        asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
        asse.tick_params(labelbottom=False, bottom=False)
        asse.margins(x=0.02)
    
        plt.savefig(f'{cartella_plot_cla}/{j}_stazioni.png', dpi=300, format='png', bbox_inches='tight')
        if pop_up_figure:
            plt.show()
        plt.close()
    
    df_riassunto_dict_errori_cla_stazioni_medie.round(3).to_csv(f'{cartella_plot_cla}/df_riassunto_dict_errori_cla_stazioni_medie.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    # %% Errori di precision, recall e f1-score - Fold
    #  ___                 _      _ _                   _    _                              _ _          __ _                                ___    _    _
    # | __|_ _ _ _ ___ _ _(_)  __| (_)  _ __ _ _ ___ __(_)__(_)___ _ _      _ _ ___ __ __ _| | |  ___   / _/ |___ ___ __ ___ _ _ ___   ___  | __|__| |__| |
    # | _|| '_| '_/ _ \ '_| | / _` | | | '_ \ '_/ -_) _| (_-< / _ \ ' \ _  | '_/ -_) _/ _` | | | / -_) |  _| |___(_-</ _/ _ \ '_/ -_) |___| | _/ _ \ / _` |
    # |___|_| |_| \___/_| |_| \__,_|_| | .__/_| \___\__|_/__/_\___/_||_( ) |_| \___\__\__,_|_|_| \___| |_| |_|   /__/\__\___/_| \___|       |_|\___/_\__,_|
    #                                  |_|                             |/
    
    df_riassunto_dict_errori_cla_fold_medie = pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in list(dict_indici_ss_cla.keys()) for y in ['calib', 'regio']], columns=modelli)
    
    for j in dict_indici_ss_cla.keys():
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=False, sharey=True)
    
        plt.suptitle(f'{j}    {id_modello_trainato}')
    
        df = copy.copy(dict_errori_cla[j]['calib'])
        df_2 = pd.DataFrame(np.nan, columns=[f'{x}_{y}' for x in fold_da_ciclare for y in modelli], index=stazioni_da_prevedere)
    
        for m in modelli:
            for i in df.index:
                s = i.split('_')[0]
                k = i.split('_')[1]
    
                df_2.loc[s, f'{k}_{m}'] = df.loc[i].loc[m]
    
        asse = axs[0]
    
        lista_boxplot = []
        dict_valori_mediane = {x: [] for x in modelli}
        for k in fold_da_ciclare:
            df_tmp = df_2[[x for x in df_2.columns if x.startswith(str(k))]]
            lista_boxplot.append(df_tmp.boxplot(ax=asse, patch_artist=True, return_type='dict', showfliers=False, widths=0.1, positions=[k - 0.3, k - 0.1, k + 0.1, k + 0.3]))
    
        for i in lista_boxplot:
    
            for medians, colonna in zip(i['medians'], df_2.columns):
                m = colonna.split('_')[1]
                dict_valori_mediane[m].append(float(medians.get_ydata()[0]))
                plt.setp(medians, color=dict_colori[colonna.split('_')[1]])
    
            for box, colonna in zip(i['boxes'], df_2.columns):
                plt.setp(box, color=dict_colori[colonna.split('_')[1]])
    
            for whiskers_1, whiskers_2, colonna in zip(
                    i['whiskers'][0:len(i['whiskers']):2],
                    i['whiskers'][1:len(i['whiskers']):2],
                    df_2.columns):
                plt.setp(whiskers_1, color=dict_colori[colonna.split('_')[1]])
                plt.setp(whiskers_2, color=dict_colori[colonna.split('_')[1]])
    
            for caps_1, caps_2, colonna in zip(
                    i['caps'][0:len(i['whiskers']):2],
                    i['caps'][1:len(i['whiskers']):2],
                    df_2.columns):
                plt.setp(caps_1, color=dict_colori[colonna.split('_')[1]])
                plt.setp(caps_2, color=dict_colori[colonna.split('_')[1]])
    
            plt.setp(i['boxes'], facecolor='None')
    
        asse.set_title('Calibrazione', loc='right', fontsize=8)
    
        asse.set_xlabel('Fold', fontsize=8)
        asse.set_ylim(dict_indici_lim_cla[j])
        asse.set_yticks(np.arange(dict_indici_lim_cla[j][0], dict_indici_lim_cla[j][1] + 0.05, 0.05))
        asse.set_xticks(fold_da_ciclare, fold_da_ciclare)
    
        asse.grid(which='major', axis='x', ls='--', lw=0.0001) # con 0 si incazza
        asse.grid(which='major', axis='y', ls='--', lw=0.3)
    
        for m in modelli:
            asse.plot([], c=dict_colori[m], label=f'{m} ({np.round(np.mean(dict_valori_mediane[m]), 2)})')
            df_riassunto_dict_errori_cla_fold_medie.loc[f'{j}_calib', m] = float(np.mean(dict_valori_mediane[m]))
    
        asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
    
        ### ### ### ### ### ### ### ### ###
    
        df = copy.copy(dict_errori_cla[j]['regio'])
        df_2 = pd.DataFrame(np.nan, columns=[f'{x}_{y}' for x in fold_da_ciclare for y in modelli], index=stazioni_da_prevedere)
    
        for i in df.index:
            s = i.split('_')[0]
            k = i.split('_')[1]
    
            for m in modelli:
                df_2.loc[s, f'{k}_{m}'] = df.loc[i].loc[m]
    
        asse = axs[1]
    
        lista_boxplot = []
        dict_valori_mediane = {x: [] for x in modelli}
        for k in fold_da_ciclare:
            df_tmp = df_2[[x for x in df_2.columns if x.startswith(str(k))]]
            lista_boxplot.append(df_tmp.boxplot(ax=asse, patch_artist=True, return_type='dict', showfliers=False, widths=0.1, positions=[k - 0.3, k - 0.1, k + 0.1, k + 0.3]))
    
        for i in lista_boxplot:
    
            for medians, colonna in zip(i['medians'], df_2.columns):
                m = colonna.split('_')[1]
                dict_valori_mediane[m].append(float(medians.get_ydata()[0]))
                plt.setp(medians, color=dict_colori[colonna.split('_')[1]])
    
            for box, colonna in zip(i['boxes'], df_2.columns):
                plt.setp(box, color=dict_colori[colonna.split('_')[1]])
    
            for whiskers_1, whiskers_2, colonna in zip(
                    i['whiskers'][0:len(i['whiskers']):2],
                    i['whiskers'][1:len(i['whiskers']):2],
                    df_2.columns):
                plt.setp(whiskers_1, color=dict_colori[colonna.split('_')[1]])
                plt.setp(whiskers_2, color=dict_colori[colonna.split('_')[1]])
    
            for caps_1, caps_2, colonna in zip(
                    i['caps'][0:len(i['whiskers']):2],
                    i['caps'][1:len(i['whiskers']):2],
                    df_2.columns):
                plt.setp(caps_1, color=dict_colori[colonna.split('_')[1]])
                plt.setp(caps_2, color=dict_colori[colonna.split('_')[1]])
    
            plt.setp(i['boxes'], facecolor='None')
    
        asse.set_title('Regionalizzazione', loc='right', fontsize=8)
    
        asse.set_xlabel('Fold', fontsize=8)
        asse.set_xticks(fold_da_ciclare, fold_da_ciclare)
    
        asse.grid(which='major', axis='x', ls='--', lw=0.0001) # con 0 si incazza
        asse.grid(which='major', axis='y', ls='--', lw=0.3)
    
        for m in modelli:
            asse.plot([], c=dict_colori[m], label=f'{m} ({np.round(np.mean(dict_valori_mediane[m]), 2)})')
            df_riassunto_dict_errori_cla_fold_medie.loc[f'{j}_regio', m] = float(np.mean(dict_valori_mediane[m]))
        asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
    
        plt.savefig(f'{cartella_plot_cla}/{j}_fold.png', dpi=300, format='png', bbox_inches='tight')
        if pop_up_figure:
            plt.show()
        plt.close()
    
    df_riassunto_dict_errori_cla_fold_medie.round(3).to_csv(f'{cartella_plot_cla}/df_riassunto_dict_errori_cla_fold_medie.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    # %% Skill Score di precision, recall e f1-score
    #  ___ _   _ _ _   ___                      _ _                   _    _                              _ _          __ _
    # / __| |_(_) | | / __| __ ___ _ _ ___   __| (_)  _ __ _ _ ___ __(_)__(_)___ _ _      _ _ ___ __ __ _| | |  ___   / _/ |___ ___ __ ___ _ _ ___
    # \__ \ / / | | | \__ \/ _/ _ \ '_/ -_) / _` | | | '_ \ '_/ -_) _| (_-< / _ \ ' \ _  | '_/ -_) _/ _` | | | / -_) |  _| |___(_-</ _/ _ \ '_/ -_)
    # |___/_\_\_|_|_| |___/\__\___/_| \___| \__,_|_| | .__/_| \___\__|_/__/_\___/_||_( ) |_| \___\__\__,_|_|_| \___| |_| |_|   /__/\__\___/_| \___|
    #                                                |_|                             |/
    
    
    def f_dict_ss_errori_cla():
        dict_ss_errori_cla = {
            x: {
                'calib': pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in stazioni_da_prevedere for y in fold_da_ciclare], columns=modelli_benchmark),
                'regio': pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in stazioni_da_prevedere for y in fold_da_ciclare], columns=modelli_benchmark)
            } for x in dict_indici_ss_cla.keys()
        }
    
        for k in fold_da_ciclare:
            f_log_ciclo_for([['dict_ss_errori_cla · Fold ', k, fold_da_ciclare]])
    
            diz_train = dict_predict[f'train_fold_{k}']
            diz_test  = dict_predict[f'test_fold_{k}']
    
            for s in stazioni_da_prevedere:
                if s in diz_train.keys():
                    c = 'calib'
                    df_k_s = diz_train[s].loc[dict_tempi[c]].dropna()
                else:
                    c = 'regio'
                    df_k_s = diz_test[s].loc[dict_tempi[c]].dropna()
    
                ### Previsione della rete
                df_errori_cla_rete = f_errori_classificazione(df_k_s[f'{s}_tp3_cla_obs'], df_k_s[f'{s}_tp3_rete_cla_soglia'])
    
                ### Previsioni dei benchmark
                for m in modelli_benchmark:
                    df_errori_cla_benchmark = f_errori_classificazione(df_k_s[f'{s}_tp3_cla_obs'], df_k_s[f'{s}_tp3_{m}_cla'])
    
                    for i in dict_indici_ss_cla.keys():
                        ss_i = f_skill_score(
                            df_errori_cla_rete.loc[i].iloc[0],
                            df_errori_cla_benchmark.loc[i].iloc[0],
                            dict_indici_ss_cla[i]
                        )
    
                        dict_ss_errori_cla[i][c].loc[f'{s}_{k}', m] = ss_i
    
        for i in dict_indici_ss_cla.keys():
            dict_ss_errori_cla[i]['calib'] = dict_ss_errori_cla[i]['calib'].dropna()
            dict_ss_errori_cla[i]['regio'] = dict_ss_errori_cla[i]['regio'].dropna()
    
        return dict_ss_errori_cla
    
    
    dict_ss_errori_cla = f_dict_ss_errori_cla()
    
    # %% Skill Score di precision, recall e f1-score - Stazioni
    #  ___ _   _ _ _   ___                      _ _                   _    _                              _ _          __ _                                ___ _           _          _
    # / __| |_(_) | | / __| __ ___ _ _ ___   __| (_)  _ __ _ _ ___ __(_)__(_)___ _ _      _ _ ___ __ __ _| | |  ___   / _/ |___ ___ __ ___ _ _ ___   ___  / __| |_ __ _ __(_)___ _ _ (_)
    # \__ \ / / | | | \__ \/ _/ _ \ '_/ -_) / _` | | | '_ \ '_/ -_) _| (_-< / _ \ ' \ _  | '_/ -_) _/ _` | | | / -_) |  _| |___(_-</ _/ _ \ '_/ -_) |___| \__ \  _/ _` |_ / / _ \ ' \| |
    # |___/_\_\_|_|_| |___/\__\___/_| \___| \__,_|_| | .__/_| \___\__|_/__/_\___/_||_( ) |_| \___\__\__,_|_|_| \___| |_| |_|   /__/\__\___/_| \___|       |___/\__\__,_/__|_\___/_||_|_|
    #                                                |_|                             |/
    
    df_riassunto_dict_ss_errori_cla_stazioni_medie = pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in list(dict_indici_ss_cla.keys()) for y in ['calib', 'regio']], columns=modelli_benchmark)
    
    for j in dict_indici_ss_cla.keys():
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=False, sharey=True)
    
        plt.suptitle(f'{j}    {id_modello_trainato}')
    
        df = copy.copy(dict_ss_errori_cla[j]['calib'])
        df_calib = pd.DataFrame(np.nan, index=stazioni_da_prevedere, columns=[f'{x}_{y}' for x in modelli_benchmark for y in ['media', '1Q', '3Q']])
    
        for s in stazioni_da_prevedere:
            df_tmp = df.loc[[x for x in df.index if s in x]]
            df_quantili = df_tmp.quantile([0.25, 0.75], interpolation='averaged_inverted_cdf')
            df_media = df_tmp.mean()
    
            for m in modelli_benchmark:
                df_calib.loc[s, f'{m}_media'] = df_media.loc[m]
                df_calib.loc[s, f'{m}_1Q'] = df_quantili.loc[0.25, m]
                df_calib.loc[s, f'{m}_3Q'] = df_quantili.loc[0.75, m]
    
        del (df)
    
        # df_calib = df_calib[[x for x  in df_calib.columns if 'rete' in x] + [f'{x}_media' for x in modelli_benchmark]]
        df_calib.columns = [x.split('_')[0] if 'media' in x else x for x in df_calib.columns]
    
        df_modelli = df_calib[modelli_benchmark]
        df_modelli = df_modelli.sort_index()
        df_modelli.columns = [f'{x} ({np.round(y, 2)})' for x, y in zip(df_modelli.columns, df_modelli.mean())]
    
        df_riassunto_dict_ss_errori_cla_stazioni_medie.loc[f'{j}_calib'] = df_modelli.mean().values
    
        asse = axs[0]
    
        df_modelli.plot(ax=asse, color=[dict_colori[x] for x in modelli_benchmark], lw=1)
        for m in modelli_benchmark:
            asse.fill_between(stazioni_da_prevedere, df_calib[f'{m}_1Q'], df_calib[f'{m}_3Q'], facecolor=dict_colori[m], edgecolor='none', alpha=0.65)
    
        asse.set_title('media sui fold, con 1Q e 3Q shaded', loc='left', fontsize=8)
        asse.set_title('Calibrazione', loc='right', fontsize=8)
        asse.set_xlabel('Stazioni', fontsize=8)
        asse.set_ylim(dict_indici_lim_ss_cla[j])
        step = 20 if j == 'recall[1]' else 10
        asse.set_yticks(np.arange(dict_indici_lim_ss_cla[j][0], dict_indici_lim_ss_cla[j][1] + step, step))
        asse.grid(which='major', axis='y', ls='--', lw=0.3)
        asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
        asse.tick_params(labelbottom=False, bottom=False)
        asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
        asse.margins(x=0.02)
    
        ### ### ### ### ### ### ### ### ###
    
        df_regio = copy.copy(dict_ss_errori_cla[j]['regio'])
        df_regio.index = [x.split('_')[0] for x in df_regio.index]
        df_regio = df_regio.sort_index()
        df_regio.columns = [f'{x} ({np.round(y, 2)})' for x, y in zip(df_regio.columns, df_regio.mean())]
    
        df_riassunto_dict_ss_errori_cla_stazioni_medie.loc[f'{j}_regio'] = df_regio.mean().values
    
        asse = axs[1]
    
        df_regio.plot(ax=asse, color=[dict_colori[x] for x in modelli_benchmark], lw=1)
    
        asse.set_title('Regionalizzazione', loc='right', fontsize=8)
        asse.set_xlabel('Stazioni', fontsize=8)
        asse.grid(which='major', axis='y', ls='--', lw=0.3)
        asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
        asse.tick_params(labelbottom=False, bottom=False)
        asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
        asse.margins(x=0.02)
    
        plt.savefig(f'{cartella_plot_cla}/{j}_ss_stazioni.png', dpi=300, format='png', bbox_inches='tight')
        if pop_up_figure:
            plt.show()
        plt.close()
    
    df_riassunto_dict_ss_errori_cla_stazioni_medie.round(3).to_csv(f'{cartella_plot_cla}/df_riassunto_dict_ss_errori_cla_stazioni_medie.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    # %% Skill Score di precision, recall e f1-score - Fold
    #  ___ _   _ _ _   ___                      _ _                   _    _                              _ _          __ _                                ___    _    _
    # / __| |_(_) | | / __| __ ___ _ _ ___   __| (_)  _ __ _ _ ___ __(_)__(_)___ _ _      _ _ ___ __ __ _| | |  ___   / _/ |___ ___ __ ___ _ _ ___   ___  | __|__| |__| |
    # \__ \ / / | | | \__ \/ _/ _ \ '_/ -_) / _` | | | '_ \ '_/ -_) _| (_-< / _ \ ' \ _  | '_/ -_) _/ _` | | | / -_) |  _| |___(_-</ _/ _ \ '_/ -_) |___| | _/ _ \ / _` |
    # |___/_\_\_|_|_| |___/\__\___/_| \___| \__,_|_| | .__/_| \___\__|_/__/_\___/_||_( ) |_| \___\__\__,_|_|_| \___| |_| |_|   /__/\__\___/_| \___|       |_|\___/_\__,_|
    #                                                |_|                             |/
    
    df_riassunto_dict_ss_errori_cla_fold_medie = pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in list(dict_indici_ss_cla.keys()) for y in ['calib', 'regio']], columns=modelli_benchmark)
    
    for j in dict_indici_ss_cla.keys():
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=False, sharey=True)
    
        plt.suptitle(f'{j}    {id_modello_trainato}')
    
        df = copy.copy(dict_ss_errori_cla[j]['calib'])
        df_2 = pd.DataFrame(np.nan, columns=[f'{x}_{y}' for x in fold_da_ciclare for y in modelli_benchmark], index=stazioni_da_prevedere)
    
        for m in modelli_benchmark:
            for i in df.index:
                s = i.split('_')[0]
                k = i.split('_')[1]
    
                df_2.loc[s, f'{k}_{m}'] = df.loc[i].loc[m]
    
        asse = axs[0]
    
        lista_boxplot = []
        dict_valori_mediane = {x: [] for x in modelli_benchmark}
        for k in fold_da_ciclare:
            df_tmp = df_2[[x for x in df_2.columns if x.startswith(str(k))]]
            lista_boxplot.append(df_tmp.boxplot(ax=asse, patch_artist=True, return_type='dict', showfliers=False, widths=0.1, positions=[k - 0.2, k, k + 0.2]))
    
        for i in lista_boxplot:
    
            for medians, colonna in zip(i['medians'], df_2.columns):
                m = colonna.split('_')[1]
                dict_valori_mediane[m].append(float(medians.get_ydata()[0]))
                plt.setp(medians, color=dict_colori[colonna.split('_')[1]])
    
            for box, colonna in zip(i['boxes'], df_2.columns):
                plt.setp(box, color=dict_colori[colonna.split('_')[1]])
    
            for whiskers_1, whiskers_2, colonna in zip(
                    i['whiskers'][0:len(i['whiskers']):2],
                    i['whiskers'][1:len(i['whiskers']):2],
                    df_2.columns):
                plt.setp(whiskers_1, color=dict_colori[colonna.split('_')[1]])
                plt.setp(whiskers_2, color=dict_colori[colonna.split('_')[1]])
    
            for caps_1, caps_2, colonna in zip(
                    i['caps'][0:len(i['whiskers']):2],
                    i['caps'][1:len(i['whiskers']):2],
                    df_2.columns):
                plt.setp(caps_1, color=dict_colori[colonna.split('_')[1]])
                plt.setp(caps_2, color=dict_colori[colonna.split('_')[1]])
    
            plt.setp(i['boxes'], facecolor='None')
    
        asse.set_title('Calibrazione', loc='right', fontsize=8)
    
        asse.set_xlabel('Fold', fontsize=8)
        asse.set_ylim(dict_indici_lim_ss_cla[j])
        step = 20 if j == 'recall[1]' else 10
        asse.set_yticks(np.arange(dict_indici_lim_ss_cla[j][0], dict_indici_lim_ss_cla[j][1] + step, step))
        asse.set_xticks(fold_da_ciclare, fold_da_ciclare)
    
        asse.grid(which='major', axis='x', ls='--', lw=0.0001) # con 0 si incazza
        asse.grid(which='major', axis='y', ls='--', lw=0.3)
    
        for m in modelli_benchmark:
            asse.plot([], c=dict_colori[m], label=f'{m} ({np.round(np.mean(dict_valori_mediane[m]), 2)})')
            df_riassunto_dict_ss_errori_cla_fold_medie.loc[f'{j}_calib', m] = float(np.mean(dict_valori_mediane[m]))
    
        asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
        asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
    
        ### ### ### ### ### ### ### ### ###
    
        df = copy.copy(dict_ss_errori_cla[j]['regio'])
        df_2 = pd.DataFrame(np.nan, columns=[f'{x}_{y}' for x in fold_da_ciclare for y in modelli_benchmark], index=stazioni_da_prevedere)
    
        for i in df.index:
            s = i.split('_')[0]
            k = i.split('_')[1]
    
            for m in modelli_benchmark:
                df_2.loc[s, f'{k}_{m}'] = df.loc[i].loc[m]
    
        asse = axs[1]
    
        lista_boxplot = []
        dict_valori_mediane = {x: [] for x in modelli_benchmark}
        for k in fold_da_ciclare:
            df_tmp = df_2[[x for x in df_2.columns if x.startswith(str(k))]]
            lista_boxplot.append(df_tmp.boxplot(ax=asse, patch_artist=True, return_type='dict', showfliers=False, widths=0.1, positions=[k - 0.2, k, k + 0.2]))
    
        for i in lista_boxplot:
    
            for medians, colonna in zip(i['medians'], df_2.columns):
                m = colonna.split('_')[1]
                dict_valori_mediane[m].append(float(medians.get_ydata()[0]))
                plt.setp(medians, color=dict_colori[colonna.split('_')[1]])
    
            for box, colonna in zip(i['boxes'], df_2.columns):
                plt.setp(box, color=dict_colori[colonna.split('_')[1]])
    
            for whiskers_1, whiskers_2, colonna in zip(
                    i['whiskers'][0:len(i['whiskers']):2],
                    i['whiskers'][1:len(i['whiskers']):2],
                    df_2.columns):
                plt.setp(whiskers_1, color=dict_colori[colonna.split('_')[1]])
                plt.setp(whiskers_2, color=dict_colori[colonna.split('_')[1]])
    
            for caps_1, caps_2, colonna in zip(
                    i['caps'][0:len(i['whiskers']):2],
                    i['caps'][1:len(i['whiskers']):2],
                    df_2.columns):
                plt.setp(caps_1, color=dict_colori[colonna.split('_')[1]])
                plt.setp(caps_2, color=dict_colori[colonna.split('_')[1]])
    
            plt.setp(i['boxes'], facecolor='None')
    
        asse.set_title('Regionalizzazione', loc='right', fontsize=8)
    
        asse.set_xlabel('Fold', fontsize=8)
        asse.set_xticks(fold_da_ciclare, fold_da_ciclare)
    
        asse.grid(which='major', axis='x', ls='--', lw=0.0001) # con 0 si incazza
        asse.grid(which='major', axis='y', ls='--', lw=0.3)
    
        for m in modelli_benchmark:
            asse.plot([], c=dict_colori[m], label=f'{m} ({np.round(np.mean(dict_valori_mediane[m]), 2)})')
            df_riassunto_dict_ss_errori_cla_fold_medie.loc[f'{j}_regio', m] = float(np.mean(dict_valori_mediane[m]))
    
        asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
        asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
    
        plt.savefig(f'{cartella_plot_cla}/{j}_ss_fold.png', dpi=300, format='png', bbox_inches='tight')
        if pop_up_figure:
            plt.show()
        plt.close()
    
    df_riassunto_dict_ss_errori_cla_fold_medie.round(3).to_csv(f'{cartella_plot_cla}/df_riassunto_dict_ss_errori_cla_fold_medie.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    # %% Errori di regressione
    #  ___                 _      _ _                              _
    # | __|_ _ _ _ ___ _ _(_)  __| (_)  _ _ ___ __ _ _ _ ___ _____(_)___ _ _  ___
    # | _|| '_| '_/ _ \ '_| | / _` | | | '_/ -_) _` | '_/ -_|_-<_-< / _ \ ' \/ -_)
    # |___|_| |_| \___/_| |_| \__,_|_| |_| \___\__, |_| \___/__/__/_\___/_||_\___|
    #                                          |___/
    
    dict_errori_reg = {
        y: {
            x: {
                'calib': pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in stazioni_da_prevedere for y in fold_da_ciclare], columns=modelli),
                'regio': pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in stazioni_da_prevedere for y in fold_da_ciclare], columns=modelli)
            } for x in dict_indici_ss_reg.keys()
        } for y in condizionamenti_reg
    }
    
    for k in fold_da_ciclare:
        f_log_ciclo_for([['f_dict_errori_reg · Fold ', k, fold_da_ciclare]])
    
        diz_train = dict_predict[f'train_fold_{k}']
        diz_test  = dict_predict[f'test_fold_{k}']
    
        for s in stazioni_da_prevedere:
            if s in diz_train.keys():
                c = 'calib'
                df_k_s = diz_train[s].loc[dict_tempi[c]].dropna()
            else:
                c = 'regio'
                df_k_s = diz_test[s].loc[dict_tempi[c]].dropna()
    
            for m in modelli:
    
                obs = df_k_s[f'{s}_tp3_reg_obs']
    
                if m == 'rete':
                    prev = df_k_s[f'{s}_tp3_{m}_cla_soglia_reg']
                else:
                    prev = df_k_s[f'{s}_tp3_{m}_reg']
    
                for cond in condizionamenti_reg:
                    df_cond = pd.concat([obs, prev], axis=1, keys=['obs', 'prev'])
    
                    if cond == 'wet_condition_osservate':
                        df_cond = df_cond[df_cond['obs'] >= soglia_pioggia_modelli]
    
                    elif cond == 'wet_condition_previste':
                        df_cond = df_cond[df_cond['prev'] > 0]
    
                    elif cond == 'true_positive':
                        df_cond = df_cond[(df_cond['obs'] >= soglia_pioggia_modelli) & (df_cond['prev'] >= soglia_pioggia_modelli)]
    
                    else: # nessun_condizionamento
                        pass
    
                    obs = df_cond['obs'].squeeze()
                    prev = df_cond['prev'].squeeze()
                    del (df_cond)
    
                    #  __  __     _           _       _
                    # |  \/  |___| |_ ___  __| |___  / |
                    # | |\/| / -_)  _/ _ \/ _` / _ \ | |
                    # |_|  |_\___|\__\___/\__,_\___/ |_|
    
                    df_errori_reg_m1 = f_errori_regressione(obs, prev).loc[dict_indici_ss_reg.keys()]
    
                    #  __  __     _           _       ___
                    # |  \/  |___| |_ ___  __| |___  |_  )
                    # | |\/| / -_)  _/ _ \/ _` / _ \  / /
                    # |_|  |_\___|\__\___/\__,_\___/ /___|
    
                    df_errori_reg_m2 = pd.DataFrame(columns=[0])
                    df_errori_reg_m2.loc['mae'] = mean_absolute_error(obs, prev)
                    df_errori_reg_m2.loc['rmse'] = root_mean_squared_error(obs, prev)
                    df_errori_reg_m2.loc['pearson'] = float(pearsonr(obs, prev).statistic)
    
                    assert np.isclose(df_errori_reg_m1.loc[['mae', 'rmse', 'pearson']].values, df_errori_reg_m2.values, atol=0.0001).all()
    
                    for i in dict_indici_ss_reg.keys():
                        valore_indice = np.round(float(df_errori_reg_m1.loc[i].iloc[0]), 3)
                        dict_errori_reg[cond][i][c].loc[f'{s}_{k}', m] = valore_indice
    
        for cond in condizionamenti_reg:
            for i in dict_indici_ss_reg.keys():
                dict_errori_reg[cond][i]['calib'] = dict_errori_reg[cond][i]['calib'].dropna()
                dict_errori_reg[cond][i]['regio'] = dict_errori_reg[cond][i]['regio'].dropna()
    
    del (k, s, c, m, i, cond, diz_train, diz_test, df_k_s, df_errori_reg_m1, df_errori_reg_m2, obs, prev, valore_indice)
    
    # %% Errori di regressione - Stazioni
    #  ___                 _      _ _                              _                      ___ _           _          _
    # | __|_ _ _ _ ___ _ _(_)  __| (_)  _ _ ___ __ _ _ _ ___ _____(_)___ _ _  ___   ___  / __| |_ __ _ __(_)___ _ _ (_)
    # | _|| '_| '_/ _ \ '_| | / _` | | | '_/ -_) _` | '_/ -_|_-<_-< / _ \ ' \/ -_) |___| \__ \  _/ _` |_ / / _ \ ' \| |
    # |___|_| |_| \___/_| |_| \__,_|_| |_| \___\__, |_| \___/__/__/_\___/_||_\___|       |___/\__\__,_/__|_\___/_||_|_|
    #                                          |___/
    
    df_riassunto_dict_errori_reg_stazioni_medie = pd.DataFrame(np.nan, index=[f'{x}_{y}-{z}' for x in list(dict_indici_ss_reg.keys()) for y in ['calib', 'regio'] for z in condizionamenti_reg], columns=modelli)
    
    for cond in condizionamenti_reg:
    
        for j in dict_indici_ss_reg.keys():
            fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=False, sharey=True)
    
            plt.suptitle(f'{j} ({cond})    {id_modello_trainato}')
    
            df = copy.copy(dict_errori_reg[cond][j]['calib'])
            df_calib = pd.DataFrame(np.nan, index=stazioni_da_prevedere, columns=[f'{x}_{y}' for x in modelli for y in ['media', '1Q', '3Q']])
    
            for s in stazioni_da_prevedere:
                df_tmp = df.loc[[x for x in df.index if s in x]]
                df_quantili = df_tmp.quantile([0.25, 0.75], interpolation='averaged_inverted_cdf')
                df_media = df_tmp.mean()
    
                for m in modelli:
                    df_calib.loc[s, f'{m}_media'] = df_media.loc[m]
                    df_calib.loc[s, f'{m}_1Q'] = df_quantili.loc[0.25, m]
                    df_calib.loc[s, f'{m}_3Q'] = df_quantili.loc[0.75, m]
    
            del (df)
    
            df_calib = df_calib[[x for x in df_calib.columns if 'rete' in x] + [f'{x}_media' for x in modelli_benchmark]]
            df_calib.columns = [x.split('_')[0] if 'media' in x else x for x in df_calib.columns]
    
            df_modelli = df_calib[modelli]
            df_modelli = df_modelli.sort_index()
            df_modelli.columns = [f'{x} ({np.round(y, 2)})' for x, y in zip(df_modelli.columns, df_modelli.mean())]
    
            df_riassunto_dict_errori_reg_stazioni_medie.loc[f'{j}_calib-{cond}'] = df_modelli.mean().values
    
            asse = axs[0]
    
            df_modelli.plot(ax=asse, color=[dict_colori[x] for x in modelli], lw=1)
            asse.fill_between(stazioni_da_prevedere, df_calib['rete_1Q'], df_calib['rete_3Q'], facecolor=dict_colori['rete'], edgecolor='none', alpha=0.65)
    
            asse.set_title('media sui fold, rete con 1Q e 3Q shaded', loc='left', fontsize=8)
            asse.set_title('Calibrazione', loc='right', fontsize=8)
            asse.set_xlabel('Stazioni', fontsize=8)
            asse.set_ylim(dict_indici_lim_reg[j])
            if j == 'mae':
                asse.set_yticks(np.arange(dict_indici_lim_reg[j][0], dict_indici_lim_reg[j][1] + 1, 1))
            asse.grid(which='major', axis='y', ls='--', lw=0.3)
            asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
            asse.tick_params(labelbottom=False, bottom=False)
            asse.margins(x=0.02)
    
            ### ### ### ### ### ### ### ### ###
    
            df_regio = copy.copy(dict_errori_reg[cond][j]['regio'])
            df_regio.index = [x.split('_')[0] for x in df_regio.index]
            df_regio = df_regio.sort_index()
            df_regio.columns = [f'{x} ({np.round(y, 2)})' for x, y in zip(df_regio.columns, df_regio.mean())]
    
            df_riassunto_dict_errori_reg_stazioni_medie.loc[f'{j}_regio-{cond}'] = df_regio.mean().values
    
            asse = axs[1]
    
            df_regio.plot(ax=asse, color=[dict_colori[x] for x in modelli], lw=1)
    
            asse.set_title('Regionalizzazione', loc='right', fontsize=8)
            asse.set_xlabel('Stazioni', fontsize=8)
            asse.grid(which='major', axis='y', ls='--', lw=0.3)
            asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
            asse.tick_params(labelbottom=False, bottom=False)
            asse.margins(x=0.02)
    
            plt.savefig(f'{cartella_plot_reg}/{cond}_{j}_stazioni.png', dpi=300, format='png', bbox_inches='tight')
            if pop_up_figure:
                plt.show()
            plt.close()
    
    df_riassunto_dict_errori_reg_stazioni_medie.round(3).to_csv(f'{cartella_plot_reg}/df_riassunto_dict_errori_reg_stazioni_medie.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    # %% Errori di regressione - Fold
    #  ___                 _      _ _                              _                      ___    _    _
    # | __|_ _ _ _ ___ _ _(_)  __| (_)  _ _ ___ __ _ _ _ ___ _____(_)___ _ _  ___   ___  | __|__| |__| |
    # | _|| '_| '_/ _ \ '_| | / _` | | | '_/ -_) _` | '_/ -_|_-<_-< / _ \ ' \/ -_) |___| | _/ _ \ / _` |
    # |___|_| |_| \___/_| |_| \__,_|_| |_| \___\__, |_| \___/__/__/_\___/_||_\___|       |_|\___/_\__,_|
    #                                          |___/
    
    df_riassunto_dict_errori_reg_fold_medie = pd.DataFrame(np.nan, index=[f'{x}_{y}-{z}' for x in list(dict_indici_ss_reg.keys()) for y in ['calib', 'regio'] for z in condizionamenti_reg], columns=modelli)
    
    for cond in condizionamenti_reg:
    
        for j in dict_indici_ss_reg.keys():
            fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=False, sharey=True)
    
            plt.suptitle(f'{j} ({cond})    {id_modello_trainato}')
    
            df = copy.copy(dict_errori_reg[cond][j]['calib'])
            df_2 = pd.DataFrame(np.nan, columns=[f'{x}_{y}' for x in fold_da_ciclare for y in modelli], index=stazioni_da_prevedere)
    
            for m in modelli:
                for i in df.index:
                    s = i.split('_')[0]
                    k = i.split('_')[1]
    
                    df_2.loc[s, f'{k}_{m}'] = df.loc[i].loc[m]
    
            asse = axs[0]
    
            lista_boxplot = []
            dict_valori_mediane = {x: [] for x in modelli}
            for k in fold_da_ciclare:
                df_tmp = df_2[[x for x in df_2.columns if x.startswith(str(k))]]
                lista_boxplot.append(df_tmp.boxplot(ax=asse, patch_artist=True, return_type='dict', showfliers=False, widths=0.1, positions=[k - 0.3, k - 0.1, k + 0.1, k + 0.3]))
    
            for i in lista_boxplot:
    
                for medians, colonna in zip(i['medians'], df_2.columns):
                    m = colonna.split('_')[1]
                    dict_valori_mediane[m].append(float(medians.get_ydata()[0]))
                    plt.setp(medians, color=dict_colori[colonna.split('_')[1]])
    
                for box, colonna in zip(i['boxes'], df_2.columns):
                    plt.setp(box, color=dict_colori[colonna.split('_')[1]])
    
                for whiskers_1, whiskers_2, colonna in zip(
                        i['whiskers'][0:len(i['whiskers']):2],
                        i['whiskers'][1:len(i['whiskers']):2],
                        df_2.columns):
                    plt.setp(whiskers_1, color=dict_colori[colonna.split('_')[1]])
                    plt.setp(whiskers_2, color=dict_colori[colonna.split('_')[1]])
    
                for caps_1, caps_2, colonna in zip(
                        i['caps'][0:len(i['whiskers']):2],
                        i['caps'][1:len(i['whiskers']):2],
                        df_2.columns):
                    plt.setp(caps_1, color=dict_colori[colonna.split('_')[1]])
                    plt.setp(caps_2, color=dict_colori[colonna.split('_')[1]])
    
                plt.setp(i['boxes'], facecolor='None')
    
            asse.set_title('Calibrazione', loc='right', fontsize=8)
    
            asse.set_xlabel('Fold', fontsize=8)
            asse.set_ylim(dict_indici_lim_reg[j])
            if j == 'mae':
                asse.set_yticks(np.arange(dict_indici_lim_reg[j][0], dict_indici_lim_reg[j][1] + 1, 1))
            asse.set_xticks(fold_da_ciclare, fold_da_ciclare)
    
            asse.grid(which='major', axis='x', ls='--', lw=0.0001) # con 0 si incazza
            asse.grid(which='major', axis='y', ls='--', lw=0.3)
    
            for m in modelli:
                asse.plot([], c=dict_colori[m], label=f'{m} ({np.round(np.mean(dict_valori_mediane[m]), 2)})')
                df_riassunto_dict_errori_reg_fold_medie.loc[f'{j}_calib-{cond}', m] = float(np.mean(dict_valori_mediane[m]))
    
            asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
    
            ### ### ### ### ### ### ### ### ###
    
            df = copy.copy(dict_errori_reg[cond][j]['regio'])
            df_2 = pd.DataFrame(np.nan, columns=[f'{x}_{y}' for x in fold_da_ciclare for y in modelli], index=stazioni_da_prevedere)
    
            for i in df.index:
                s = i.split('_')[0]
                k = i.split('_')[1]
    
                for m in modelli:
                    df_2.loc[s, f'{k}_{m}'] = df.loc[i].loc[m]
    
            asse = axs[1]
    
            lista_boxplot = []
            dict_valori_mediane = {x: [] for x in modelli}
            for k in fold_da_ciclare:
                df_tmp = df_2[[x for x in df_2.columns if x.startswith(str(k))]]
                lista_boxplot.append(df_tmp.boxplot(ax=asse, patch_artist=True, return_type='dict', showfliers=False, widths=0.1, positions=[k - 0.3, k - 0.1, k + 0.1, k + 0.3]))
    
            for i in lista_boxplot:
    
                for medians, colonna in zip(i['medians'], df_2.columns):
                    m = colonna.split('_')[1]
                    dict_valori_mediane[m].append(float(medians.get_ydata()[0]))
                    plt.setp(medians, color=dict_colori[colonna.split('_')[1]])
    
                for box, colonna in zip(i['boxes'], df_2.columns):
                    plt.setp(box, color=dict_colori[colonna.split('_')[1]])
    
                for whiskers_1, whiskers_2, colonna in zip(
                        i['whiskers'][0:len(i['whiskers']):2],
                        i['whiskers'][1:len(i['whiskers']):2],
                        df_2.columns):
                    plt.setp(whiskers_1, color=dict_colori[colonna.split('_')[1]])
                    plt.setp(whiskers_2, color=dict_colori[colonna.split('_')[1]])
    
                for caps_1, caps_2, colonna in zip(
                        i['caps'][0:len(i['whiskers']):2],
                        i['caps'][1:len(i['whiskers']):2],
                        df_2.columns):
                    plt.setp(caps_1, color=dict_colori[colonna.split('_')[1]])
                    plt.setp(caps_2, color=dict_colori[colonna.split('_')[1]])
    
                plt.setp(i['boxes'], facecolor='None')
    
            asse.set_title('Regionalizzazione', loc='right', fontsize=8)
    
            asse.set_xlabel('Fold', fontsize=8)
            asse.set_xticks(fold_da_ciclare, fold_da_ciclare)
    
            asse.grid(which='major', axis='x', ls='--', lw=0.0001) # con 0 si incazza
            asse.grid(which='major', axis='y', ls='--', lw=0.3)
    
            for m in modelli:
                asse.plot([], c=dict_colori[m], label=f'{m} ({np.round(np.mean(dict_valori_mediane[m]), 2)})')
                df_riassunto_dict_errori_reg_fold_medie.loc[f'{j}_regio-{cond}', m] = float(np.mean(dict_valori_mediane[m]))
            asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
    
            plt.savefig(f'{cartella_plot_reg}/{cond}_{j}_fold.png', dpi=300, format='png', bbox_inches='tight')
            if pop_up_figure:
                plt.show()
            plt.close()
    
        df_riassunto_dict_errori_reg_fold_medie.round(3).to_csv(f'{cartella_plot_reg}/df_riassunto_dict_errori_reg_fold_medie.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    # %% Skill Score degli errori di regressione
    #  ___ _   _ _ _   ___                      _          _ _                       _      _ _                              _
    # / __| |_(_) | | / __| __ ___ _ _ ___   __| |___ __ _| (_)  ___ _ _ _ _ ___ _ _(_)  __| (_)  _ _ ___ __ _ _ _ ___ _____(_)___ _ _  ___
    # \__ \ / / | | | \__ \/ _/ _ \ '_/ -_) / _` / -_) _` | | | / -_) '_| '_/ _ \ '_| | / _` | | | '_/ -_) _` | '_/ -_|_-<_-< / _ \ ' \/ -_)
    # |___/_\_\_|_|_| |___/\__\___/_| \___| \__,_\___\__, |_|_| \___|_| |_| \___/_| |_| \__,_|_| |_| \___\__, |_| \___/__/__/_\___/_||_\___|
    #                                                |___/                                               |___/
    
    dict_ss_errori_reg = {
        y: {
            x: {
                'calib': pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in stazioni_da_prevedere for y in fold_da_ciclare], columns=modelli_benchmark),
                'regio': pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in stazioni_da_prevedere for y in fold_da_ciclare], columns=modelli_benchmark)
            } for x in dict_indici_ss_reg.keys()
        } for y in condizionamenti_reg
    }
    
    for k in fold_da_ciclare:
        f_log_ciclo_for([['dict_ss_errori_reg · Fold ', k, fold_da_ciclare]])
    
        diz_train = dict_predict[f'train_fold_{k}']
        diz_test  = dict_predict[f'test_fold_{k}']
    
        for s in stazioni_da_prevedere:
            if s in diz_train.keys():
                c = 'calib'
                df_k_s = diz_train[s].loc[dict_tempi[c]].dropna()
            else:
                c = 'regio'
                df_k_s = diz_test[s].loc[dict_tempi[c]].dropna()
    
            obs = df_k_s[f'{s}_tp3_reg_obs']
            prev_rete_org = df_k_s[f'{s}_tp3_rete_cla_soglia_reg']
    
            for m in modelli_benchmark:
                prev_bench_org = df_k_s[f'{s}_tp3_{m}_reg']
    
                assert not np.isclose(prev_rete_org.values, prev_bench_org.values, atol=0.0001).all(), 'prev_rete == prev_bench'
    
                for cond in condizionamenti_reg:
                    df_cond_rete = pd.concat([obs, prev_rete_org], axis=1, keys=['obs', 'prev'])
                    df_cond_bench = pd.concat([obs, prev_bench_org], axis=1, keys=['obs', 'prev'])
    
                    if cond == 'wet_condition_osservate':
                        df_cond_rete = df_cond_rete[df_cond_rete['obs'] >= soglia_pioggia_modelli]
                        df_cond_bench = df_cond_bench[df_cond_bench['obs'] >= soglia_pioggia_modelli]
    
                    elif cond == 'wet_condition_previste':
                        df_cond_rete = df_cond_rete[df_cond_rete['prev'] > 0]
                        df_cond_bench = df_cond_bench[df_cond_bench['prev'] > 0]
    
                    elif cond == 'true_positive':
                        df_cond_rete = df_cond_rete[(df_cond_rete['obs'] >= soglia_pioggia_modelli) & (df_cond_rete['prev'] >= soglia_pioggia_modelli)]
                        df_cond_bench = df_cond_bench[(df_cond_bench['obs'] >= soglia_pioggia_modelli) & (df_cond_bench['prev'] >= soglia_pioggia_modelli)]
    
                    else: # nessun_condizionamento
                        pass
    
                    obs_rete = df_cond_rete['obs'].squeeze()
                    prev_rete = df_cond_rete['prev'].squeeze()
                    obs_bench = df_cond_bench['obs'].squeeze()
                    prev_bench = df_cond_bench['prev'].squeeze()
                    del (df_cond_rete, df_cond_bench)
    
                    df_errori_reg_rete = f_errori_regressione(obs_rete, prev_rete)
                    df_errori_reg_bench = f_errori_regressione(obs_bench, prev_bench)
    
                    assert not np.isclose(df_errori_reg_rete.values, df_errori_reg_bench.values, atol=0.0001).all(), 'df_errori_reg_rete == df_errori_reg_bench'
    
                    for i in dict_indici_ss_reg.keys():
                        ss_i = f_skill_score(
                            df_errori_reg_rete.loc[i].iloc[0],
                            df_errori_reg_bench.loc[i].iloc[0],
                            dict_indici_ss_reg[i]
                        )
    
                        dict_ss_errori_reg[cond][i][c].loc[f'{s}_{k}', m] = ss_i
    
        for cond in condizionamenti_reg:
            for i in dict_indici_ss_reg.keys():
                dict_ss_errori_reg[cond][i]['calib'] = dict_ss_errori_reg[cond][i]['calib'].dropna()
                dict_ss_errori_reg[cond][i]['regio'] = dict_ss_errori_reg[cond][i]['regio'].dropna()
    
    del (k, s, c, m, i, cond, diz_train, diz_test, df_k_s, df_errori_reg_rete, df_errori_reg_bench, obs, prev_rete, prev_bench, prev_rete_org, prev_bench_org, ss_i)
    
    # %% Skill Score degli errori di regressione - Stazioni
    #  ___ _   _ _ _   ___                      _          _ _                       _      _ _                              _                      ___ _           _          _
    # / __| |_(_) | | / __| __ ___ _ _ ___   __| |___ __ _| (_)  ___ _ _ _ _ ___ _ _(_)  __| (_)  _ _ ___ __ _ _ _ ___ _____(_)___ _ _  ___   ___  / __| |_ __ _ __(_)___ _ _ (_)
    # \__ \ / / | | | \__ \/ _/ _ \ '_/ -_) / _` / -_) _` | | | / -_) '_| '_/ _ \ '_| | / _` | | | '_/ -_) _` | '_/ -_|_-<_-< / _ \ ' \/ -_) |___| \__ \  _/ _` |_ / / _ \ ' \| |
    # |___/_\_\_|_|_| |___/\__\___/_| \___| \__,_\___\__, |_|_| \___|_| |_| \___/_| |_| \__,_|_| |_| \___\__, |_| \___/__/__/_\___/_||_\___|       |___/\__\__,_/__|_\___/_||_|_|
    #                                                |___/                                               |___/
    
    df_riassunto_dict_ss_errori_reg_stazioni_medie = pd.DataFrame(np.nan, index=[f'{x}_{y}-{z}' for x in list(dict_indici_ss_reg.keys()) for y in ['calib', 'regio'] for z in condizionamenti_reg], columns=modelli_benchmark)
    
    for cond in condizionamenti_reg:
        for j in dict_indici_ss_reg.keys():
            fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=False, sharey=True)
    
            plt.suptitle(f'{j} ({cond})    {id_modello_trainato}')
    
            df = copy.copy(dict_ss_errori_reg[cond][j]['calib'])
            df_calib = pd.DataFrame(np.nan, index=stazioni_da_prevedere, columns=[f'{x}_{y}' for x in modelli_benchmark for y in ['media', '1Q', '3Q']])
    
            for s in stazioni_da_prevedere:
                df_tmp = df.loc[[x for x in df.index if s in x]]
                df_quantili = df_tmp.quantile([0.25, 0.75], interpolation='averaged_inverted_cdf')
                df_media = df_tmp.mean()
    
                for m in modelli_benchmark:
                    df_calib.loc[s, f'{m}_media'] = df_media.loc[m]
                    df_calib.loc[s, f'{m}_1Q'] = df_quantili.loc[0.25, m]
                    df_calib.loc[s, f'{m}_3Q'] = df_quantili.loc[0.75, m]
    
            del (df)
    
            # df_calib = df_calib[[x for x  in df_calib.columns if 'rete' in x] + [f'{x}_media' for x in modelli_benchmark]]
            df_calib.columns = [x.split('_')[0] if 'media' in x else x for x in df_calib.columns]
    
            df_modelli = df_calib[modelli_benchmark]
            df_modelli = df_modelli.sort_index()
            df_modelli.columns = [f'{x} ({np.round(y, 2)})' for x, y in zip(df_modelli.columns, df_modelli.mean())]
    
            df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'{j}_calib-{cond}'] = df_modelli.mean().values
    
            asse = axs[0]
    
            df_modelli.plot(ax=asse, color=[dict_colori[x] for x in modelli_benchmark], lw=1)
            for m in modelli_benchmark:
                asse.fill_between(stazioni_da_prevedere, df_calib[f'{m}_1Q'], df_calib[f'{m}_3Q'], facecolor=dict_colori[m], edgecolor='none', alpha=0.65)
    
            asse.set_title('media sui fold, con 1Q e 3Q shaded', loc='left', fontsize=8)
            asse.set_title('Calibrazione', loc='right', fontsize=8)
            asse.set_xlabel('Stazioni', fontsize=8)
            asse.set_ylim(dict_indici_lim_ss_reg[j])
            asse.set_yticks(np.arange(dict_indici_lim_ss_reg[j][0], dict_indici_lim_ss_reg[j][1] + 10, 10))
            asse.grid(which='major', axis='y', ls='--', lw=0.3)
            asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
            asse.tick_params(labelbottom=False, bottom=False)
            asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
            asse.margins(x=0.02)
    
            ### ### ### ### ### ### ### ### ###
    
            df_regio = copy.copy(dict_ss_errori_reg[cond][j]['regio'])
            df_regio.index = [x.split('_')[0] for x in df_regio.index]
            df_regio = df_regio.sort_index()
            df_regio.columns = [f'{x} ({np.round(y, 2)})' for x, y in zip(df_regio.columns, df_regio.mean())]
    
            df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'{j}_regio-{cond}'] = df_regio.mean().values
    
            asse = axs[1]
    
            df_regio.plot(ax=asse, color=[dict_colori[x] for x in modelli_benchmark], lw=1)
    
            asse.set_title('Regionalizzazione', loc='right', fontsize=8)
            asse.set_xlabel('Stazioni', fontsize=8)
            asse.grid(which='major', axis='y', ls='--', lw=0.3)
            asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
            asse.tick_params(labelbottom=False, bottom=False)
            asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
            asse.margins(x=0.02)
    
            plt.savefig(f'{cartella_plot_reg}/{cond}_{j}_ss_stazioni.png', dpi=300, format='png', bbox_inches='tight')
            if pop_up_figure:
                plt.show()
            plt.close()
    
    df_riassunto_dict_ss_errori_reg_stazioni_medie.round(3).to_csv(f'{cartella_plot_reg}/df_riassunto_dict_ss_errori_reg_stazioni_medie.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    # %% Skill Score degli errori di regressione - Fold
    #  ___ _   _ _ _   ___                      _          _ _                       _      _ _                              _                      ___    _    _
    # / __| |_(_) | | / __| __ ___ _ _ ___   __| |___ __ _| (_)  ___ _ _ _ _ ___ _ _(_)  __| (_)  _ _ ___ __ _ _ _ ___ _____(_)___ _ _  ___   ___  | __|__| |__| |
    # \__ \ / / | | | \__ \/ _/ _ \ '_/ -_) / _` / -_) _` | | | / -_) '_| '_/ _ \ '_| | / _` | | | '_/ -_) _` | '_/ -_|_-<_-< / _ \ ' \/ -_) |___| | _/ _ \ / _` |
    # |___/_\_\_|_|_| |___/\__\___/_| \___| \__,_\___\__, |_|_| \___|_| |_| \___/_| |_| \__,_|_| |_| \___\__, |_| \___/__/__/_\___/_||_\___|       |_|\___/_\__,_|
    #                                                |___/                                               |___/
    
    df_riassunto_dict_ss_errori_reg_fold_medie = pd.DataFrame(np.nan, index=[f'{x}_{y}-{z}' for x in list(dict_indici_ss_reg.keys()) for y in ['calib', 'regio'] for z in condizionamenti_reg], columns=modelli_benchmark)
    
    for cond in condizionamenti_reg:
        for j in dict_indici_ss_reg.keys():
            fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=False, sharey=True)
    
            plt.suptitle(f'{j} ({cond})    {id_modello_trainato}')
    
            df = copy.copy(dict_ss_errori_reg[cond][j]['calib'])
            df_2 = pd.DataFrame(np.nan, columns=[f'{x}_{y}' for x in fold_da_ciclare for y in modelli_benchmark], index=stazioni_da_prevedere)
    
            for m in modelli_benchmark:
                for i in df.index:
                    s = i.split('_')[0]
                    k = i.split('_')[1]
    
                    df_2.loc[s, f'{k}_{m}'] = df.loc[i].loc[m]
    
            asse = axs[0]
    
            lista_boxplot = []
            dict_valori_mediane = {x: [] for x in modelli_benchmark}
            for k in fold_da_ciclare:
                df_tmp = df_2[[x for x in df_2.columns if x.startswith(str(k))]]
                lista_boxplot.append(df_tmp.boxplot(ax=asse, patch_artist=True, return_type='dict', showfliers=False, widths=0.1, positions=[k - 0.2, k, k + 0.2]))
    
            for i in lista_boxplot:
    
                for medians, colonna in zip(i['medians'], df_2.columns):
                    m = colonna.split('_')[1]
                    dict_valori_mediane[m].append(float(medians.get_ydata()[0]))
                    plt.setp(medians, color=dict_colori[colonna.split('_')[1]])
    
                for box, colonna in zip(i['boxes'], df_2.columns):
                    plt.setp(box, color=dict_colori[colonna.split('_')[1]])
    
                for whiskers_1, whiskers_2, colonna in zip(
                        i['whiskers'][0:len(i['whiskers']):2],
                        i['whiskers'][1:len(i['whiskers']):2],
                        df_2.columns):
                    plt.setp(whiskers_1, color=dict_colori[colonna.split('_')[1]])
                    plt.setp(whiskers_2, color=dict_colori[colonna.split('_')[1]])
    
                for caps_1, caps_2, colonna in zip(
                        i['caps'][0:len(i['whiskers']):2],
                        i['caps'][1:len(i['whiskers']):2],
                        df_2.columns):
                    plt.setp(caps_1, color=dict_colori[colonna.split('_')[1]])
                    plt.setp(caps_2, color=dict_colori[colonna.split('_')[1]])
    
                plt.setp(i['boxes'], facecolor='None')
    
            asse.set_title('Calibrazione', loc='right', fontsize=8)
    
            asse.set_xlabel('Fold', fontsize=8)
            asse.set_ylim(dict_indici_lim_ss_reg[j])
            step = 20 if j == 'recall[1]' else 10
            asse.set_yticks(np.arange(dict_indici_lim_ss_reg[j][0], dict_indici_lim_ss_reg[j][1] + step, step))
            asse.set_xticks(fold_da_ciclare, fold_da_ciclare)
    
            asse.grid(which='major', axis='x', ls='--', lw=0.0001) # con 0 si incazza
            asse.grid(which='major', axis='y', ls='--', lw=0.3)
    
            for m in modelli_benchmark:
                asse.plot([], c=dict_colori[m], label=f'{m} ({np.round(np.mean(dict_valori_mediane[m]), 2)})')
                df_riassunto_dict_ss_errori_reg_fold_medie.loc[f'{j}_calib-{cond}', m] = float(np.mean(dict_valori_mediane[m]))
    
            asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
            asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
    
            ### ### ### ### ### ### ### ### ###
    
            df = copy.copy(dict_ss_errori_reg[cond][j]['regio'])
            df_2 = pd.DataFrame(np.nan, columns=[f'{x}_{y}' for x in fold_da_ciclare for y in modelli_benchmark], index=stazioni_da_prevedere)
    
            for i in df.index:
                s = i.split('_')[0]
                k = i.split('_')[1]
    
                for m in modelli_benchmark:
                    df_2.loc[s, f'{k}_{m}'] = df.loc[i].loc[m]
    
            asse = axs[1]
    
            lista_boxplot = []
            dict_valori_mediane = {x: [] for x in modelli_benchmark}
            for k in fold_da_ciclare:
                df_tmp = df_2[[x for x in df_2.columns if x.startswith(str(k))]]
                lista_boxplot.append(df_tmp.boxplot(ax=asse, patch_artist=True, return_type='dict', showfliers=False, widths=0.1, positions=[k - 0.2, k, k + 0.2]))
    
            for i in lista_boxplot:
    
                for medians, colonna in zip(i['medians'], df_2.columns):
                    m = colonna.split('_')[1]
                    dict_valori_mediane[m].append(float(medians.get_ydata()[0]))
                    plt.setp(medians, color=dict_colori[colonna.split('_')[1]])
    
                for box, colonna in zip(i['boxes'], df_2.columns):
                    plt.setp(box, color=dict_colori[colonna.split('_')[1]])
    
                for whiskers_1, whiskers_2, colonna in zip(
                        i['whiskers'][0:len(i['whiskers']):2],
                        i['whiskers'][1:len(i['whiskers']):2],
                        df_2.columns):
                    plt.setp(whiskers_1, color=dict_colori[colonna.split('_')[1]])
                    plt.setp(whiskers_2, color=dict_colori[colonna.split('_')[1]])
    
                for caps_1, caps_2, colonna in zip(
                        i['caps'][0:len(i['whiskers']):2],
                        i['caps'][1:len(i['whiskers']):2],
                        df_2.columns):
                    plt.setp(caps_1, color=dict_colori[colonna.split('_')[1]])
                    plt.setp(caps_2, color=dict_colori[colonna.split('_')[1]])
    
                plt.setp(i['boxes'], facecolor='None')
    
            asse.set_title('Regionalizzazione', loc='right', fontsize=8)
    
            asse.set_xlabel('Fold', fontsize=8)
            asse.set_xticks(fold_da_ciclare, fold_da_ciclare)
    
            asse.grid(which='major', axis='x', ls='--', lw=0.0001) # con 0 si incazza
            asse.grid(which='major', axis='y', ls='--', lw=0.3)
    
            for m in modelli_benchmark:
                asse.plot([], c=dict_colori[m], label=f'{m} ({np.round(np.mean(dict_valori_mediane[m]), 2)})')
                df_riassunto_dict_ss_errori_reg_fold_medie.loc[f'{j}_regio-{cond}', m] = float(np.mean(dict_valori_mediane[m]))
    
            asse.legend(prop={'size': 6}, ncol=4, loc='lower center', columnspacing=0.8)
            asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
    
            plt.savefig(f'{cartella_plot_reg}/{cond}-{j}_ss_fold.png', dpi=300, format='png', bbox_inches='tight')
            if pop_up_figure:
                plt.show()
            plt.close()
    
    df_riassunto_dict_ss_errori_reg_fold_medie.round(3).to_csv(f'{cartella_plot_reg}/df_riassunto_dict_ss_errori_reg_fold_medie.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    # %% Errori dei percentili
    #  ___                 _      _     _                            _   _ _ _
    # | __|_ _ _ _ ___ _ _(_)  __| |___(_)  _ __  ___ _ _ __ ___ _ _| |_(_) (_)
    # | _|| '_| '_/ _ \ '_| | / _` / -_) | | '_ \/ -_) '_/ _/ -_) ' \  _| | | |
    # |___|_| |_| \___/_| |_| \__,_\___|_| | .__/\___|_| \__\___|_||_\__|_|_|_|
    #                                      |_|
    
    dict_percentili = {y: {x: pd.DataFrame(index=lista_percentili) for x in ['obs'] + modelli} for y in ['calib', 'regio']}
    
    for k in fold_da_ciclare:
        f_log_ciclo_for([['f_dict_percentili · Fold ', k, fold_da_ciclare]])
    
        diz_train = dict_predict[f'train_fold_{k}']
        diz_test  = dict_predict[f'test_fold_{k}']
    
        for s in stazioni_da_prevedere:
            if s in diz_train.keys():
                c = 'calib'
                df_k_s = diz_train[s].loc[dict_tempi[c]].dropna()
            else:
                c = 'regio'
                df_k_s = diz_test[s].loc[dict_tempi[c]].dropna()
    
            obs = df_k_s[f'{s}_tp3_reg_obs']
            obs = obs[obs >= soglia_pioggia_modelli].squeeze()
            sr = pd.Series(np.percentile(obs, lista_percentili, method='averaged_inverted_cdf'), name=f'{s}_{c}_obs_{k}')
            dict_percentili[c]['obs'] = pd.concat([dict_percentili[c]['obs'], sr], axis=1)
            
            for m in modelli:
    
                if m == 'rete':
                    prev = df_k_s[f'{s}_tp3_{m}_cla_soglia_reg']
                else:
                    prev = df_k_s[f'{s}_tp3_{m}_reg']
    
                prev = prev[prev >= soglia_pioggia_modelli].squeeze()
                sr = pd.Series(np.percentile(prev, lista_percentili, method='averaged_inverted_cdf'), name=f'{s}_{c}_{m}_{k}')
                dict_percentili[c][m] = pd.concat([dict_percentili[c][m], sr], axis=1)
    
    ##################
    ##################
    
    
    def f_mae(osservato, previsto):
        return mean_absolute_error([osservato], [previsto])
    
    
    def f_nmae(osservato, previsto):
        return 100 * (np.sum(abs(previsto - osservato)) / np.sum(abs(osservato)))
    
    
    dict_errori_percentili = {x: {z: {y: None for y in modelli} for z in ['mae', 'nmae']} for x in ['calib', 'regio']}
    
    for c in ['calib', 'regio']:
    
        df_obs = dict_percentili[c]['obs']
    
        for m in modelli:
            f_log_ciclo_for([['dict_errori_percentili ', c, ['calib', 'regio']], ['Modello ', m, modelli]])
    
            df_prev = dict_percentili[c][m]
    
            mae_vettoriale = np.vectorize(lambda o, p: f_mae(o, p))
            nmae_vettoriale = np.vectorize(lambda o, p: f_nmae(o, p))
    
            df_mae = pd.DataFrame(mae_vettoriale(df_obs, df_prev), index=lista_percentili, columns=df_prev.columns)
            df_nmae = pd.DataFrame(nmae_vettoriale(df_obs, df_prev), index=lista_percentili, columns=df_prev.columns)
    
            dict_errori_percentili[c]['mae'][m] = pd.DataFrame(mae_vettoriale(df_obs, df_prev), index=lista_percentili, columns=df_prev.columns)
            dict_errori_percentili[c]['nmae'][m] = pd.DataFrame(nmae_vettoriale(df_obs, df_prev), index=lista_percentili, columns=df_prev.columns)
    
    ##################
    ##################
    
    df_riassunto_dict_errori_percentili = pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in ['mae', 'nmae'] for y in ['calib', 'regio']], columns=modelli)
    
    dict_df_ss_percentili = {'calib': {}, 'regio': {}}
    
    lista_errori_p = ['mae', 'nmae'] # ['mae', 'nmae'] oppure solo ['mae']
    
    for grafico_ylog in [True, False]:
        
        fig, axs = plt.subplots(len(lista_errori_p), 2, figsize=(7, 9))
        fig.suptitle(f'Indici percentili    {id_modello_trainato}', y=0.92)
        
        for ind_c, c in enumerate(['calib', 'regio']):
        
            for ind_i, i in enumerate(lista_errori_p):
        
                try:
                    asse = axs[ind_i, ind_c]
                except IndexError:
                    asse = axs[ind_c]
        
                df_modelli = pd.DataFrame()
        
                for m in modelli:
                    df = dict_errori_percentili[c][i][m]
        
                    df_modelli[m] = df.mean(axis=1)
                    df_modelli[f'{m}_std'] = df.std(axis=1)
                    
                # for m in modelli:
                #     asse.fill_between(lista_percentili, df_modelli[m] - df_modelli[f'{m}_std'], df_modelli[m] + df_modelli[f'{m}_std'], facecolor=dict_colori[m], edgecolor='none', alpha=0.65, zorder=2)
        
                df_modelli = df_modelli[modelli]
                dict_df_ss_percentili[c][i] = df_modelli
                df_modelli.columns = [f'{x} ({np.round(df_modelli[x].mean(), 2)})' for x in df_modelli.columns]
                df_modelli.plot(ax=asse, lw=1.5, legend=True, color=[dict_colori[x] for x in modelli], zorder=2, logy=grafico_ylog)
    
                ################
                ################
        
                asse.margins(x=0.02)
        
                if i == 'mae':
                    if grafico_ylog:
                        asse.set_ylim(0.01, pow(10, 1))
                    else:
                        asse.set_ylim(0, 10)
                else:
                    if grafico_ylog:
                        asse.set_ylim(0.01, pow(700, 1))
                    else:
                        asse.set_ylim(0, 700)
                    
                    asse.set_xlabel('Percentiles', fontsize=9)
        
                if ind_c == 1:
                    asse.set_ylabel(i, fontsize=10, weight='bold', labelpad=5)
        
                if c == 'calib' and ind_i == 0:
                    asse.set_title('Calibrazione')
                elif c == 'regio' and ind_i == 0:
                    asse.set_title('Regionalizzazione')
        
                asse.set_xlim(-2, 102) if lista_percentili[0] == 0 else asse.set_xlim(lista_percentili[0], 100)
                asse.set_xticks([0, 25, 50, 80, 90, 100]) if lista_percentili[0] == 0 else asse.set_xticks(np.arange(lista_percentili[0], 100 + 2, 2))
                # asse.set_xticks(lista_fold)
                asse.tick_params(axis='x', labelsize=9, labelbottom=True, bottom=True)
                asse.grid(which='major', axis='x', ls='--', lw=0.5)
                
                df_riassunto_dict_errori_percentili.loc[f'{i}_{c}'] = [float(x.split()[-1][1:-1]) for x in df_modelli.columns]
                
        plt.savefig(f'{cartella_plot_reg}/errori_mae-p_nmae-p_grafico_ylog_{grafico_ylog}.png', dpi=300, format='png', bbox_inches='tight')
        if pop_up_figure:
            plt.show()
        plt.close()
    
        if grafico_ylog:
            df_riassunto_dict_errori_percentili.round(3).to_csv(f'{cartella_plot_reg}/df_riassunto_dict_errori_percentili.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    # %% Skill Score degli errori dei percentili
    #  ___ _   _ _ _   ___                      _          _ _                       _      _     _                            _   _ _ _ 
    # / __| |_(_) | | / __| __ ___ _ _ ___   __| |___ __ _| (_)  ___ _ _ _ _ ___ _ _(_)  __| |___(_)  _ __  ___ _ _ __ ___ _ _| |_(_) (_)
    # \__ \ / / | | | \__ \/ _/ _ \ '_/ -_) / _` / -_) _` | | | / -_) '_| '_/ _ \ '_| | / _` / -_) | | '_ \/ -_) '_/ _/ -_) ' \  _| | | |
    # |___/_\_\_|_|_| |___/\__\___/_| \___| \__,_\___\__, |_|_| \___|_| |_| \___/_| |_| \__,_\___|_| | .__/\___|_| \__\___|_||_\__|_|_|_|
    #                                                |___/                                           |_|                                 
    
    df_riassunto_dict_ss_errori_percentili = pd.DataFrame(np.nan, index=[f'{x}_{y}' for x in ['mae', 'nmae'] for y in ['calib', 'regio']], columns=modelli_benchmark)
    
    fig, axs = plt.subplots(len(lista_errori_p), 2, figsize=(7, 9))
    fig.suptitle(f'Skill Score dei percentili    {id_modello_trainato}', y=0.92)
    
    for ind_c, c in enumerate(['calib', 'regio']):
    
        for ind_i, i in enumerate(lista_errori_p):
    
            try:
                asse = axs[ind_i, ind_c]
            except IndexError:
                asse = axs[ind_c]
    
            df_ss = pd.DataFrame()
            
            df_modelli = dict_df_ss_percentili[c][i]
            df_modelli.columns = [x.split()[0] for x in df_modelli.columns]
            
            for m in modelli_benchmark:
                
                for p in lista_percentili:
                    df_ss.loc[p, m] = f_skill_score(df_modelli.loc[p, 'rete'], df_modelli.loc[p, m], 0)
                    
                df_riassunto_dict_ss_errori_percentili.loc[f'{i}_{c}', m] = float(np.mean(df_ss[m]))
    
            df_ss.columns = [f'{x} ({np.round(df_ss[x].mean(), 2)})' for x in df_ss.columns]
            df_ss.plot(ax=asse, lw=1.5, legend=True, color=[dict_colori[x] for x in modelli_benchmark], zorder=2, logy=False)
    
            ################
            ################
    
            asse.margins(x=0.02)
            asse.axhline(y=0, color='black', ls='--', lw=0.6, zorder=-100)
    
            asse.set_ylim(-200, 150)
            asse.set_xlabel('Percentiles', fontsize=9)
    
            if ind_c == 1:
                asse.set_ylabel(i, fontsize=10, weight='bold', labelpad=5)
    
            if c == 'calib' and ind_i == 0:
                asse.set_title('Calibrazione')
            elif c == 'regio' and ind_i == 0:
                asse.set_title('Regionalizzazione')
    
            asse.set_xlim(-2, 102) if lista_percentili[0] == 0 else asse.set_xlim(lista_percentili[0], 100)
            asse.set_xticks([0, 25, 50, 80, 90, 100]) if lista_percentili[0] == 0 else asse.set_xticks(np.arange(lista_percentili[0], 100 + 2, 2))
            
            # asse.set_xticks(lista_fold)
            asse.tick_params(axis='x', labelsize=9, labelbottom=True, bottom=True)
            asse.grid(which='major', axis='x', ls='--', lw=0.5)
            
    plt.savefig(f'{cartella_plot_reg}/ss_mae-p_nmae-p_grafico.png', dpi=300, format='png', bbox_inches='tight')
    if pop_up_figure:
        plt.show()
    plt.close()
    
    df_riassunto_dict_ss_errori_percentili.round(3).to_csv(f'{cartella_plot_reg}/df_riassunto_dict_ss_errori_percentili.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    # %% PDF e CDF condizionate
    #  ___ ___  ___          ___ ___  ___                  _ _    _               _
    # | _ \   \| __|  ___   / __|   \| __|  __ ___ _ _  __| (_)__(_)___ _ _  __ _| |_ ___
    # |  _/ |) | _|  / -_) | (__| |) | _|  / _/ _ \ ' \/ _` | |_ / / _ \ ' \/ _` |  _/ -_)
    # |_| |___/|_|   \___|  \___|___/|_|   \__\___/_||_\__,_|_/__|_\___/_||_\__,_|\__\___|
    
    
    
    
    # %% Reliability Diagram
    #  ___     _ _      _    _ _ _ _          ___  _
    # | _ \___| (_)__ _| |__(_) (_) |_ _  _  |   \(_)__ _ __ _ _ _ __ _ _ __
    # |   / -_) | / _` | '_ \ | | |  _| || | | |) | / _` / _` | '_/ _` | '  \
    # |_|_\___|_|_\__,_|_.__/_|_|_|\__|\_, | |___/|_\__,_\__, |_| \__,_|_|_|_|
    #                                  |__/              |___/
    
    
    
    
    # %% Precision-Recall Curve con AUC
    #  ___            _    _             ___             _ _    ___                                   _  _   _  ___
    # | _ \_ _ ___ __(_)__(_)___ _ _ ___| _ \___ __ __ _| | |  / __|  _ _ ___ _____   __ ___ _ _     /_\| | | |/ __|
    # |  _/ '_/ -_) _| (_-< / _ \ ' \___|   / -_) _/ _` | | | | (_| || | '_\ V / -_) / _/ _ \ ' \   / _ \ |_| | (__
    # |_| |_| \___\__|_/__/_\___/_||_|  |_|_\___\__\__,_|_|_|  \___\_,_|_|  \_/\___| \__\___/_||_| /_/ \_\___/ \___|





print(f'\n\nDone plot.py {id_modello_trainato}')
