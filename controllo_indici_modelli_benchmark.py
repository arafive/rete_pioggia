
import os
import copy
import pickle
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

from tabulate import tabulate

from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

from skaftafell import f_crea_cartella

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

cartella_output_plot = f_crea_cartella('./controllo_indici_modelli_benchmark')

# %%
dict_colori = {'rete': 'tab:blue', 'MOLOCH': 'tab:orange', 'ECMWF': 'tab:green', 'BOLAM': 'tab:red', 'obs': 'tab:purple'}

cartella_madre_modelli = './Pioggia_AIxtreme/Costruzione_dataset_AIxtreme/Liguria'
cartella_madre_osservati = '../query_db_osservati_AIxtreme/Osservazioni_Liguria/osservati'

cartella_feature = './preprocessing/Liguria/0_24/3h/k_5/anno_test_2024/anni_train_2020_2021_2022_2023/dataset_A/ECMWF/feature_pioggia_True'
dict_stazioni_kfoldate = pickle.load(open(f'{cartella_feature}/dict_stazioni_kfoldate.pkl', 'rb'))
stazioni_da_prevedere = sorted(dict_stazioni_kfoldate['train_fold_1'] + dict_stazioni_kfoldate['test_fold_1'])

anni    = [2020, 2021, 2022, 2023, 2024]
indici  = ['precision' , 'recall', 'f1', 'pearson']
modelli = ['ECMWF', 'BOLAM', 'MOLOCH']

dict_previsioni = {x: {y: {z: None for z in stazioni_da_prevedere} for y in anni} for x in modelli}

for m in modelli:
    print(m)
    sub_cartella = f'{cartella_madre_modelli}/{m}/00/0-24/dataset_A'
    
    for s in stazioni_da_prevedere:
        nome_df = f'df_0-24_{s}_{m}_Liguria.csv'
        df = pd.read_csv(f'{sub_cartella}/{nome_df}', index_col=0, parse_dates=True)
        
        for a in anni:
            sr = df.loc[[x for x in df.index if x.year == a]][f'tp3_A_{s}']
            
            dict_previsioni[m][a][s] = sr

##############
##############
# %%
# a = 2020
# s = 'CFUNZ'
# range_temporale = pd.date_range(f'{a}-05-01 00:00:00', f'{a}-06-01 00:00:00', freq='3h')

# obs = pd.read_csv(f'{cartella_madre_osservati}/{s}.csv', index_col=0, parse_dates=True)['Precipitazione [mm/3h]']
# obs = obs.loc[[x for x in obs.index if x.year == a]]
# obs.name = 'obs'

# ecmwf = dict_previsioni['ECMWF'][a][s]
# ecmwf.name = 'EMCWF'

# bolam = dict_previsioni['BOLAM'][a][s]
# bolam.name = 'BOLAM'

# moloch = dict_previsioni['MOLOCH'][a][s]
# moloch.name = 'MOLOCH'

# df_s = pd.concat([obs, ecmwf, bolam, moloch], axis=1).dropna().loc[range_temporale]

# df_s.plot(color=[dict_colori[x] for x in ['obs'] + modelli], lw=1)
# plt.axhline(y=0.2, color='black', ls='--', lw=1, zorder=-100)
# plt.show()
# plt.close()

# %%

dict_risultati = {x: {y: pd.DataFrame(np.nan, index=stazioni_da_prevedere, columns=modelli) for y in indici} for x in anni}

for a in anni:
    
    for m in modelli:
        print(a, m)
        
        for s in stazioni_da_prevedere:
            obs = pd.read_csv(f'{cartella_madre_osservati}/{s}.csv', index_col=0, parse_dates=True)['Precipitazione [mm/3h]']
            prev = dict_previsioni[m][a][s]
            df_prev_obs = pd.concat([prev, obs], axis=1).dropna()
            
            obs_01 = np.where(df_prev_obs.iloc[:, 0] >= 0.2, 1, 0)
            prev_01 = np.where(df_prev_obs.iloc[:, 1] >= 0.2, 1, 0)
            
            obs_pearson = np.where(df_prev_obs.iloc[:, 0] >= 0.2, df_prev_obs.iloc[:, 0], 0)
            prev_pearson = np.where(df_prev_obs.iloc[:, 1] >= 0.2, df_prev_obs.iloc[:, 1], 0)

            precision_m2 = precision_score(obs_01, prev_01, zero_division=0)
            recall_m2 = recall_score(obs_01, prev_01, zero_division=0)
            f1_m2 = f1_score(obs_01, prev_01, zero_division=0)
            
            if obs_pearson.shape[0] == 0:
                pearson_m2 = 0
            else:
                pearson_m2 = float(stats.pearsonr(obs_pearson, prev_pearson).statistic)
            
            dict_risultati[a]['precision'].loc[s, m] = precision_m2
            dict_risultati[a]['recall'].loc[s, m] = recall_m2
            dict_risultati[a]['f1'].loc[s, m] = f1_m2
            
            if obs_pearson.shape[0] == 0:
                dict_risultati[a]['pearson'].loc[s, m] = 0
            else:
                dict_risultati[a]['pearson'].loc[s, m] = pearson_m2

# %%

df_medie = pd.DataFrame(np.nan, index=modelli, columns=indici)
df_medie_annuali = pd.DataFrame(np.nan, index=anni, columns=[f'{x}_{y}' for x in modelli for y in indici])

for p in indici:
    
    lista_medie = []
    
    fig, axs = plt.subplots(1, len(anni), figsize=(12, 4))
    fig.suptitle(p)
    
    for ax, a in zip(axs.flat, anni):
        ax.set_title(a)
        ax.set_ylim(0, 1)
        
        df = copy.copy(dict_risultati[a][p]) 
        medie = df.mean().round(3).values
        df.columns = [f'{x} [{y}]' for x, y in zip(df.columns, medie)]
        
        df.plot(ax=ax, color=[dict_colori[x] for x in modelli], lw=0.7)
        
        ax.legend(prop={'size': 6}, loc='lower left', columnspacing=0.8)
        ax.tick_params(labelbottom=False, bottom=False)
        
        df_medie_annuali.loc[a, f'ECMWF_{p}'] = float(medie[0])
        df_medie_annuali.loc[a, f'BOLAM_{p}'] = float(medie[1])
        df_medie_annuali.loc[a, f'MOLOCH_{p}'] = float(medie[2])
        
        lista_medie.append(medie)

    plt.savefig(f'{cartella_output_plot}/{p}_annuali.png', dpi=600, format='png', bbox_inches='tight')
    # plt.show()
    plt.close()
    
    df_medie[p] = np.mean(lista_medie, axis=0)
    
print(f"\n{tabulate(df_medie, tablefmt='simple', headers='keys')}\n")

print(f"\n{tabulate(df_medie_annuali, tablefmt='simple', headers='keys')}\n")

# %%
### Medie annuali composte
lista_liste_anni = [list(comb) for r in range(1, len(anni)) for comb in itertools.combinations(anni, r)]
df_media_anni_composti = pd.DataFrame(np.nan, index=df_medie_annuali.columns, columns=[str(x) for x in lista_liste_anni])

for lista_anni in lista_liste_anni:
    df_tmp = df_medie_annuali.loc[[x for x in lista_anni]]
    
    df_media_anni_composti[str(lista_anni)] = df_tmp.mean(axis=0)

df_media_anni_composti = df_media_anni_composti.round(3)

###############
###############

df_medie_annuali_per_plot = copy.copy(df_medie_annuali)
df_medie_annuali_per_plot.index = [f'{x}-01-01' for x in df_medie_annuali_per_plot.index]
df_medie_annuali_per_plot.index = pd.to_datetime(df_medie_annuali_per_plot.index)

fig, axs = plt.subplots(1, len(indici), figsize=(10, 3))

for ax, p in zip(axs.flat, indici):
    df_tmp = df_medie_annuali[[x for x in df_medie_annuali.columns if p in x]]
    df_tmp.columns = [x.split('_')[0] for x in df_tmp.columns]
    
    df_tmp.plot(ax=ax, color=[dict_colori[x] for x in modelli], lw=1, marker='.', legend=False)
    ax.set_title(p)
    ax.set_ylim(0.2, 1)
    
axs[0].legend(prop={'size': 7}, loc='lower left', columnspacing=0.8)

plt.savefig(f'{cartella_output_plot}/indici_annuali_per_modello.png', dpi=600, format='png', bbox_inches='tight')
# plt.show()
plt.close()
