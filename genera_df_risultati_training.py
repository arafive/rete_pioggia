
import os
import ast
import configparser

import pandas as pd
import numpy as np

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/test/rete_pioggia',
    '/run/media/daniele.carnevale/Daniele2TB/test/rete_pioggia',
]

cartella_lavoro = [x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0]
os.chdir(cartella_lavoro)
del (lista_possibili_cartelle_lavoro)


def f_nan_se_manca(df, indice1, indice2, alternativa):
    try:
        df.loc[(indice1, indice2), _id] = config.get(f'TRAINING-{indice1}', indice2)
    except configparser.NoOptionError:
        df.loc[(indice1, indice2), _id] = alternativa

    return df


# %%
lista_id_training = [x.replace('training_', '') for x in sorted(os.listdir('./training'))]
lista_id_plot     = [x.replace('plot_', '') for x in sorted(os.listdir('./plot'))]

id_comuni = sorted(list(set(lista_id_plot) & set(lista_id_training)))

df_risultati_training = pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=['Indice-1', 'Indice-2']))

for _id in id_comuni:
    print(_id)

    #  _            _      _
    # | |_ _ _ __ _(_)_ _ (_)_ _  __ _
    # |  _| '_/ _` | | ' \| | ' \/ _` |
    #  \__|_| \__,_|_|_||_|_|_||_\__, |
    #                            |___/

    config = configparser.ConfigParser()
    config.read(f'./training/training_{_id}/config.ini')

    ########################

    cartella_feature = config.get('TRAINING-COMMON', 'cartella_feature')
    df_risultati_training.loc[('COMMON', 'forecast_lead_time'), _id] = cartella_feature.split('/')[3]
    df_risultati_training.loc[('COMMON', 'anno_di_test'), _id] = cartella_feature.split('/')[6].split('_')[-1]
    df_risultati_training.loc[('COMMON', 'anni_di_train'), _id] = cartella_feature.split('/')[7].split('_', 2)[-1]
    df_risultati_training.loc[('COMMON', 'feature_modello'), _id] = cartella_feature.split('/')[-2]
    df_risultati_training.loc[('COMMON', 'feature_pioggia'), _id] = bool(cartella_feature.split('/')[-1].split('_')[-1])

    ########################

    df_risultati_training.loc[('CLA', 'tipo_di_scaler'), _id] = config.get('TRAINING-CLA', 'tipo_di_scaler')
    df_risultati_training.loc[('CLA', 'nodi_Dense'), _id] = '_'.join([str(x) for x in ast.literal_eval(config.get('TRAINING-CLA', 'nodi_Dense'))])
    df_risultati_training.loc[('CLA', 'coeff_Dense'), _id] = '_'.join([str(x) for x in ast.literal_eval(config.get('TRAINING-CLA', 'coeff_Dense'))])
    df_risultati_training.loc[('CLA', 'coeff_Dropout'), _id] = '_'.join([str(x) for x in ast.literal_eval(config.get('TRAINING-CLA', 'coeff_Dropout'))])
    df_risultati_training.loc[('CLA', 'loss'), _id] = config.get('TRAINING-CLA', 'loss')
    df_risultati_training.loc[('CLA', 'lr'), _id] = config.get('TRAINING-CLA', 'lr')
    df_risultati_training.loc[('CLA', 'epoche'), _id] = config.get('TRAINING-CLA', 'epoche')
    df_risultati_training.loc[('CLA', 'batch_size'), _id] = config.get('TRAINING-CLA', 'batch_size')
    df_risultati_training.loc[('CLA', 'early_stopping'), _id] = config.getboolean('TRAINING-CLA', 'early_stopping')
    df_risultati_training.loc[('CLA', 'reduce_lr'), _id] = config.getboolean('TRAINING-CLA', 'reduce_lr')

    if config.getboolean('TRAINING-CLA', 'reduce_lr'):
        df_risultati_training.loc[('CLA', 'reduce_lr_monitora_min_lr'), _id] = float(config.get('TRAINING-CLA', 'reduce_lr_monitora_min_lr'))
    else:
        df_risultati_training.loc[('CLA', 'reduce_lr_monitora_min_lr'), _id] = ''

    try:
        df_risultati_training.loc[('CLA', 'model_checkpoint'), _id] = config.getboolean('TRAINING-CLA', 'model_checkpoint')
    except configparser.NoOptionError:
        df_risultati_training.loc[('CLA', 'model_checkpoint'), _id] = False

    try:
        df_risultati_training.loc[('CLA', 'pesi'), _id] = config.getboolean('TRAINING-CLA', 'pesi')
        if config.getboolean('TRAINING-CLA', 'pesi'):
            df_risultati_training.loc[('CLA', 'sample_o_class_weight'), _id] = config.get('TRAINING-CLA', 'sample_o_class_weight')
            df_risultati_training.loc[('CLA', 'metodo_pesi'), _id] = config.get('TRAINING-CLA', 'metodo_pesi')
            df_risultati_training.loc[('CLA', 'esp_pesi_cumulata'), _id] = float(config.get('TRAINING-CLA', 'esp_pesi_cumulata'))
        else:
            df_risultati_training.loc[('CLA', 'sample_o_class_weight'), _id] = ''
            df_risultati_training.loc[('CLA', 'metodo_pesi'), _id] = ''
            df_risultati_training.loc[('CLA', 'esp_pesi_cumulata'), _id] = ''

    except configparser.NoOptionError:
        df_risultati_training.loc[('CLA', 'pesi'), _id] = False
        df_risultati_training.loc[('CLA', 'sample_o_class_weight'), _id] = ''
        df_risultati_training.loc[('CLA', 'metodo_pesi'), _id] = ''
        df_risultati_training.loc[('CLA', 'esp_pesi_cumulata'), _id] = ''

    try:
        df_risultati_training.loc[('CLA', 'lr_customizzato'), _id] = config.getboolean('TRAINING-CLA', 'lr_customizzato')
        if config.getboolean('TRAINING-CLA', 'lr_customizzato'):
            df_risultati_training.loc[('CLA', 'tipo_di_decrescita'), _id] = config.get('TRAINING-CLA', 'tipo_di_decrescita')
            df_risultati_training.loc[('CLA', 'lr_iniziale'), _id] = float(config.get('TRAINING-CLA', 'lr_iniziale'))
            df_risultati_training.loc[('CLA', 'lr_minimo'), _id] = float(config.get('TRAINING-CLA', 'lr_minimo'))
            df_risultati_training.loc[('CLA', 'max_epoche'), _id] = int(config.get('TRAINING-CLA', 'max_epoche'))
        else:
            df_risultati_training.loc[('CLA', 'tipo_di_decrescita'), _id] = ''
            df_risultati_training.loc[('CLA', 'lr_iniziale'), _id] = ''
            df_risultati_training.loc[('CLA', 'lr_minimo'), _id] = ''
            df_risultati_training.loc[('CLA', 'max_epoche'), _id] = ''

    except configparser.NoOptionError:
        df_risultati_training.loc[('CLA', 'lr_customizzato'), _id] = False
        df_risultati_training.loc[('CLA', 'tipo_di_decrescita'), _id] = ''
        df_risultati_training.loc[('CLA', 'lr_iniziale'), _id] = ''
        df_risultati_training.loc[('CLA', 'lr_minimo'), _id] = ''
        df_risultati_training.loc[('CLA', 'max_epoche'), _id] = ''

    df_risultati_training.loc[('CLA', 'metrica_soglia_migliore'), _id] = config.get('TRAINING-CLA', 'metrica_soglia_migliore')

    ########################

    df_risultati_training.loc[('REG', 'cosa_uso_per_il_reg'), _id] = config.get('TRAINING-REG', 'cosa_uso_per_il_regressore')
    df_risultati_training.loc[('REG', 'iniz_pesi_dal_cla'), _id] = config.getboolean('TRAINING-REG', 'inizializzazione_pesi_dal_classificatore')
    df_risultati_training.loc[('REG', 'tipo_di_scaler_feature'), _id] = config.get('TRAINING-REG', 'tipo_di_scaler_feature')
    df_risultati_training.loc[('REG', 'scalo_il_target'), _id] = config.getboolean('TRAINING-REG', 'scalo_il_target')

    if config.getboolean('TRAINING-REG', 'scalo_il_target'):
        df_risultati_training.loc[('REG', 'tipo_di_scaler_target'), _id] = config.get('TRAINING-REG', 'tipo_di_scaler_target')
    else:
        df_risultati_training.loc[('REG', 'tipo_di_scaler_target'), _id] = ''

    df_risultati_training.loc[('REG', 'train_del_core'), _id] = config.getboolean('TRAINING-REG', 'train_del_core')
    df_risultati_training.loc[('REG', 'loss'), _id] = config.get('TRAINING-REG', 'loss')
    df_risultati_training.loc[('REG', 'lr'), _id] = config.get('TRAINING-REG', 'lr')
    df_risultati_training.loc[('REG', 'epoche'), _id] = config.get('TRAINING-REG', 'epoche')
    df_risultati_training.loc[('REG', 'batch_size'), _id] = config.get('TRAINING-REG', 'batch_size')
    df_risultati_training.loc[('REG', 'early_stopping'), _id] = config.getboolean('TRAINING-REG', 'early_stopping')
    df_risultati_training.loc[('REG', 'reduce_lr'), _id] = config.getboolean('TRAINING-REG', 'reduce_lr')

    if config.getboolean('TRAINING-REG', 'reduce_lr'):
        df_risultati_training.loc[('REG', 'reduce_lr_monitora_min_lr'), _id] = float(config.get('TRAINING-REG', 'reduce_lr_monitora_min_lr'))
    else:
        df_risultati_training.loc[('REG', 'reduce_lr_monitora_min_lr'), _id] = ''

    try:
        df_risultati_training.loc[('REG', 'model_checkpoint'), _id] = config.getboolean('TRAINING-REG', 'model_checkpoint')
    except configparser.NoOptionError:
        df_risultati_training.loc[('REG', 'model_checkpoint'), _id] = False

    try:
        df_risultati_training.loc[('REG', 'pesi'), _id] = config.getboolean('TRAINING-REG', 'pesi')
        if config.getboolean('TRAINING-REG', 'pesi'):
            df_risultati_training.loc[('REG', 'metodo_pesi'), _id] = config.get('TRAINING-REG', 'metodo_pesi')
            df_risultati_training.loc[('REG', 'esp_pesi_cumulata'), _id] = float(config.get('TRAINING-REG', 'esp_pesi_cumulata'))
        else:
            df_risultati_training.loc[('REG', 'metodo_pesi'), _id] = ''
            df_risultati_training.loc[('REG', 'esp_pesi_cumulata'), _id] = ''

    except configparser.NoOptionError:
        df_risultati_training.loc[('REG', 'pesi'), _id] = False
        df_risultati_training.loc[('REG', 'metodo_pesi'), _id] = ''
        df_risultati_training.loc[('REG', 'esp_pesi_cumulata'), _id] = ''

    try:
        df_risultati_training.loc[('REG', 'lr_customizzato'), _id] = config.getboolean('TRAINING-REG', 'lr_customizzato')
        if config.getboolean('TRAINING-REG', 'lr_customizzato'):
            df_risultati_training.loc[('REG', 'tipo_di_decrescita'), _id] = config.get('TRAINING-REG', 'tipo_di_decrescita')
            df_risultati_training.loc[('REG', 'lr_iniziale'), _id] = float(config.get('TRAINING-REG', 'lr_iniziale'))
            df_risultati_training.loc[('REG', 'lr_minimo'), _id] = float(config.get('TRAINING-REG', 'lr_minimo'))
            df_risultati_training.loc[('REG', 'max_epoche'), _id] = int(config.get('TRAINING-REG', 'max_epoche'))
        else:
            df_risultati_training.loc[('REG', 'tipo_di_decrescita'), _id] = ''
            df_risultati_training.loc[('REG', 'lr_iniziale'), _id] = ''
            df_risultati_training.loc[('REG', 'lr_minimo'), _id] = ''
            df_risultati_training.loc[('REG', 'max_epoche'), _id] = ''

    except configparser.NoOptionError:
        df_risultati_training.loc[('REG', 'lr_customizzato'), _id] = False
        df_risultati_training.loc[('REG', 'tipo_di_decrescita'), _id] = ''
        df_risultati_training.loc[('REG', 'lr_iniziale'), _id] = ''
        df_risultati_training.loc[('REG', 'lr_minimo'), _id] = ''
        df_risultati_training.loc[('REG', 'max_epoche'), _id] = ''

    #       _     _                               _
    #  _ __| |___| |_   ___   ___ _ _ _ _ ___ _ _(_)
    # | '_ \ / _ \  _| |___| / -_) '_| '_/ _ \ '_| |
    # | .__/_\___/\__|       \___|_| |_| \___/_| |_|
    # |_|

    df_riassunto_dict_ss_errori_cla_stazioni_medie = pd.read_csv(f'./plot/plot_{_id}/classificazione/df_riassunto_dict_ss_errori_cla_stazioni_medie.csv', index_col=0)

    for c in ['calib', 'regio']:
        df_risultati_training.loc[(f'f1-score_{c}', 'ECMWF'), _id] = float(df_riassunto_dict_ss_errori_cla_stazioni_medie.loc[f'f1-score[1]_{c}', 'ECMWF'])
        df_risultati_training.loc[(f'f1-score_{c}', 'BOLAM'), _id] = float(df_riassunto_dict_ss_errori_cla_stazioni_medie.loc[f'f1-score[1]_{c}', 'BOLAM'])
        df_risultati_training.loc[(f'f1-score_{c}', 'MOLOCH'), _id] = float(df_riassunto_dict_ss_errori_cla_stazioni_medie.loc[f'f1-score[1]_{c}', 'MOLOCH'])

    df_riassunto_dict_ss_errori_reg_stazioni_medie = pd.read_csv(f'./plot/plot_{_id}/regressione/df_riassunto_dict_ss_errori_reg_stazioni_medie.csv', index_col=0)

    for c in ['calib', 'regio']:
        df_risultati_training.loc[(f'rmse_{c}_WCO', 'ECMWF'), _id] = float(df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'rmse_{c}-wet_condition_osservate', 'ECMWF'])
        df_risultati_training.loc[(f'rmse_{c}_WCO', 'BOLAM'), _id] = float(df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'rmse_{c}-wet_condition_osservate', 'BOLAM'])
        df_risultati_training.loc[(f'rmse_{c}_WCO', 'MOLOCH'), _id] = float(df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'rmse_{c}-wet_condition_osservate', 'MOLOCH'])

    for c in ['calib', 'regio']:
        df_risultati_training.loc[(f'rmse_{c}_WCP', 'ECMWF'), _id] = float(df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'rmse_{c}-wet_condition_previste', 'ECMWF'])
        df_risultati_training.loc[(f'rmse_{c}_WCP', 'BOLAM'), _id] = float(df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'rmse_{c}-wet_condition_previste', 'BOLAM'])
        df_risultati_training.loc[(f'rmse_{c}_WCP', 'MOLOCH'), _id] = float(df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'rmse_{c}-wet_condition_previste', 'MOLOCH'])

    for c in ['calib', 'regio']:
        df_risultati_training.loc[(f'rmse_{c}_TP', 'ECMWF'), _id] = float(df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'rmse_{c}-true_positive', 'ECMWF'])
        df_risultati_training.loc[(f'rmse_{c}_TP', 'BOLAM'), _id] = float(df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'rmse_{c}-true_positive', 'BOLAM'])
        df_risultati_training.loc[(f'rmse_{c}_TP', 'MOLOCH'), _id] = float(df_riassunto_dict_ss_errori_reg_stazioni_medie.loc[f'rmse_{c}-true_positive', 'MOLOCH'])

    df_riassunto_dict_ss_errori_percentili = pd.read_csv(f'./plot/plot_{_id}/regressione/df_riassunto_dict_ss_errori_percentili.csv', index_col=0)

    for c in ['calib', 'regio']:
        df_risultati_training.loc[(f'mae-p_{c}', 'ECMWF'), _id] = float(df_riassunto_dict_ss_errori_percentili.loc[f'mae_{c}', 'ECMWF'])
        df_risultati_training.loc[(f'mae-p_{c}', 'BOLAM'), _id] = float(df_riassunto_dict_ss_errori_percentili.loc[f'mae_{c}', 'BOLAM'])
        df_risultati_training.loc[(f'mae-p_{c}', 'MOLOCH'), _id] = float(df_riassunto_dict_ss_errori_percentili.loc[f'mae_{c}', 'MOLOCH'])

#           _      _           _
# __ ____ _| |_  _| |_ __ _ __(_)___ _ _  ___
# \ V / _` | | || |  _/ _` |_ / / _ \ ' \/ -_)
#  \_/\__,_|_|\_,_|\__\__,_/__|_\___/_||_\___|

### Valuto il miglior modello di classificazione

df_cla = df_risultati_training.loc[[x for x in df_risultati_training.index.get_level_values('Indice-1') if x.startswith('f1')]]
medie_risultati_cla = df_cla.mean().astype(float).round(3).sort_values(ascending=False).to_frame()

### Aggiungo una sorta di "podio" per i risultati
medie_risultati_cla[1] = range(1, len(medie_risultati_cla) + 1)
medie_risultati_cla = medie_risultati_cla.loc[df_cla.columns]
riga_medie_risultati_cla = [f'[{y}] {x}' for x, y in zip(medie_risultati_cla[0], medie_risultati_cla[1])]
df_risultati_training.loc[('Res-CLA', 'medie'), :] = pd.Series(riga_medie_risultati_cla, index=df_risultati_training.columns)
modello_migliore_cla = df_cla.mean().idxmax(skipna=True)
print(f'\nIl miglior modello di classificazione è {modello_migliore_cla}')

### Valuto il miglior modello di regressione

df_reg = df_risultati_training.loc[[x for x in df_risultati_training.index.get_level_values('Indice-1') if x.startswith('mae') or x.startswith('rmse')]]
medie_risultati_reg = df_reg.mean().astype(float).round(3).sort_values(ascending=False).to_frame()

### Aggiungo una sorta di "podio" per i risultati
medie_risultati_reg[1] = range(1, len(medie_risultati_reg) + 1)
medie_risultati_reg = medie_risultati_reg.loc[df_reg.columns]
riga_medie_risultati_reg = [f'[{y}] {x}' for x, y in zip(medie_risultati_reg[0], medie_risultati_reg[1])]
df_risultati_training.loc[('Res-REG', 'medie'), :] = pd.Series(riga_medie_risultati_reg, index=df_risultati_training.columns)
modello_migliore_reg = df_reg.mean().idxmax(skipna=True)
print(f'\nIl miglior modello di regressione è {modello_migliore_reg}')

### Li metto dal più recente al meno recente
df_risultati_training = df_risultati_training.reindex(sorted(df_risultati_training.columns, reverse=True), axis=1)
df_risultati_training.to_csv('./df_risultati_training.csv', index=True, header=True, mode='w', na_rep=np.nan)

# %%
df_risultati_training = df_risultati_training.astype(str)

# Funzione per colorare il testo
def color_text(val):
    if val == 'True':
        return 'color: green'
    elif val == 'False':
        return 'color: red'
    return ''


# Salva direttamente con stile
df_risultati_training.style.map(color_text).to_excel('./df_risultati_training.xlsx', index=True, engine='openpyxl')

# %%
from openpyxl import load_workbook

workbook = load_workbook('./df_risultati_training.xlsx')
worksheet = workbook.active

# 1 Excel unit ≈ 0.26 cm
excel_unit = 30
for col in worksheet.columns:
    max_length = max(len(str(cell.value)) for cell in col)  # Determina la lunghezza massima del testo
    col_letter = col[0].column_letter
    worksheet.column_dimensions[col_letter].width = excel_unit

# Salva le modifiche
workbook.save('./df_risultati_training.xlsx')

print('\n\nDone')
