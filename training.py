"""Script di training."""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0 = DEBUG, 1 = INFO, 2 = WARNING, 3 = ERROR
os.environ['TF_XLA_FLAGS'] = '--xla_disable_eager_execution'

import ast
import time
import pickle
import configparser
import multiprocessing

import numpy as np
import pandas as pd

from tensorflow.keras import callbacks
from tensorflow.keras.utils import set_random_seed
from tensorflow.config.experimental import enable_op_determinism

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/test/rete_pioggia',
    '/run/media/daniele.carnevale/Daniele2TB/test/rete_pioggia',
    '/project/meteo/DanieleC/rete_pioggia',
    '/auto_teo/teo_fs/dcarnevale/rete_pioggia'
]

os.chdir([x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0])
del (lista_possibili_cartelle_lavoro)

if os.getcwd() == '/auto_teo/teo_fs/dcarnevale/rete_pioggia':
    # Hide CUDA logging messages
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    # Use one GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = '3'

from funzioni import f_logger
from funzioni import f_crea_cartella
from funzioni import f_log_ciclo_for
from funzioni import f_copia_script_originali
from funzioni import f_creazione_df_feature
from funzioni import f_perfezionamento_df_feature
from funzioni import f_creazione_df_osservati
from funzioni import f_train_test_split
from funzioni import f_applica_scaler
from funzioni import f_printa_sbilanciamento
from funzioni import f_modello_rete
from funzioni import f_param_fit
from funzioni import f_param_early_stopping
from funzioni import f_param_reduce_lr
from funzioni import f_param_model_checkpoint
from funzioni import f_controllo_param_vs_sample
from funzioni import f_plot_TF_model
from funzioni import f_fit_modello
from funzioni import f_predict_modello
from funzioni import f_cerco_la_soglia_migliore
from funzioni import f_printa_report_cla
from funzioni import f_printa_errori_reg
from funzioni import f_prendo_istanti_per_regressore
from funzioni import f_confronta_liste_di_array
from funzioni import f_assegna_pesi_training
from funzioni import f_ricalibrazione_Caplin
from funzioni import f_ricalibrazione_temperature_scaling
from funzioni import f_learning_rate_customizzato

# %%
print(r"""
  _             _       _
 | |           (_)     (_)
 | |_ _ __ __ _ _ _ __  _ _ __   __ _       _ __  _   _
 | __| '__/ _` | | '_ \| | '_ \ / _` |     | '_ \| | | |
 | |_| | | (_| | | | | | | | | | (_| |  _  | |_) | |_| |
  \__|_|  \__,_|_|_| |_|_|_| |_|\__, | (_) | .__/ \__, |
                                 __/ |     | |     __/ |
                                |___/      |_|    |___/

""")

logger = f_logger('DEBUG')

id_script = int(time.time()) # int(time.time())
logger.info(f'Identificativo: {id_script}')

logger.debug('CARICO IL FILE config.ini DI QUESTO SCRIPT DI TRAINING')

config = configparser.ConfigParser()
config.read('./config.ini')

### Devo ridefinirlo adesso che ho importato il config altrimenti non potrei usare i primi messaggi di info e debug sopra
logger = f_logger(config.get('COMMON', 'livello_minimo_logging'))

cartella_feature = config.get('TRAINING-COMMON', 'cartella_feature')
logger.debug(f'Cartella dei file di preprocessing : {cartella_feature}')

fold_da_ciclare  = range(1, int(cartella_feature.split('k_')[1][0]) + 1)

dict_ricerca_parametri_cla = ast.literal_eval(config.get('TRAINING-COMMON', 'dict_ricerca_parametri_cla'))
dict_ricerca_parametri_reg = ast.literal_eval(config.get('TRAINING-COMMON', 'dict_ricerca_parametri_reg'))

set_random_seed(int(config.get('COMMON', 'seed')))
enable_op_determinism()

### MODALITÀ DI TEST
if 'skaftafell' in os.uname().nodename or 'lenovo' in os.uname().nodename:
    ### Disattivo la modalità di test se sono altrove, ad esempio su miniera
    print()
    logger.info('MODALITÀ TEST ATTIVA')
    print()

    # fold_da_ciclare = [1]
    id_script = 'test'
    logger.info(f'Identificativo: {id_script}')
    verbose = 2
    fattore_test = 0.1
    config.set('TRAINING-CLA', 'epoche', '10')
    config.set('TRAINING-REG', 'epoche', '10')
    # config.set('TRAINING-CLA', 'cerco_la_soglia_migliore', 'False')

cartella_output_training = f_crea_cartella(f'./training/training_{id_script}')
f_copia_script_originali(['./config.ini', './training.py', './funzioni.py'], cartella_output_training)

assert os.path.exists(cartella_feature), '\'cartella_feature\' non esiste'

# %%

print()
logger.debug('INIZIO DEL CICLO DI TRAINING SUI FOLD')
print()

# def f_ciclo_fold(k):
for k in fold_da_ciclare:
    f_log_ciclo_for([['* Fold ', k, list(fold_da_ciclare)]])

    cartella_output_training_k = f_crea_cartella(f'{cartella_output_training}/fold_{k}')

    logger.info('CARICAMENTO E PREPROCESSING DEI DATAFRAME DELLE FEATURE DEI MODELLI')
    df_feature, df_indici = f_creazione_df_feature(cartella_feature, f'train_k_{k}')

    logger.info('PERFEZIONAMENTO DEI DATAFRAME DELLE FEATURE CON LE OPZIONI E \'lista_var_da_non_usare\'')
    df_feature = f_perfezionamento_df_feature(df_feature, config)

    logger.info('ESTRAGGO GLI OSSERVATI ELIMINANDOLI DAL DATAFRAME DELLE FEATURE')
    df_osservato_reg_orig, df_osservato_cla = f_creazione_df_osservati(df_feature, config, soglia_pioggia=0.2)

    #   ___ _            _  __ _            _
    #  / __| |__ _ _____(_)/ _(_)__ __ _ __(_)___ _ _  ___
    # | (__| / _` (_-<_-< |  _| / _/ _` |_ / / _ \ ' \/ -_)
    #  \___|_\__,_/__/__/_|_| |_\__\__,_/__|_\___/_||_\___|

    logger.info('PREPROCESSING PER LA CLASSIFICAZIONE')
    dict_train_test_split = f_train_test_split(df_feature, df_osservato_cla, df_indici, config)
    df_X_train_cla      = dict_train_test_split['df_X_train']
    df_X_val_cla        = dict_train_test_split['df_X_val']
    df_y_train_cla      = dict_train_test_split['df_y_train']
    df_y_val_cla        = dict_train_test_split['df_y_val']
    df_indici_train_cla = dict_train_test_split['df_indici_train']
    df_indici_val_cla   = dict_train_test_split['df_indici_val']
    del (dict_train_test_split)

    logger.info('APPLICO LO SCALER PER LA CLASSIFICAZIONE')
    dict_applica_scaler = f_applica_scaler(df_X_train_cla, df_X_val_cla, df_y_train_cla, df_y_val_cla, config, cla_reg='cla')
    X_train_cla = dict_applica_scaler['X_train']
    X_val_cla   = dict_applica_scaler['X_val']
    y_train_cla = dict_applica_scaler['y_train']
    y_val_cla   = dict_applica_scaler['y_val']
    scaler_cla  = dict_applica_scaler['scaler_X']
    ### Non c'è 'scaler_y' per la classificazione
    del (dict_applica_scaler)

    X_train_val_cla = scaler_cla.transform(df_feature)

    if 'test' in str(id_script):
        ind_feat_train_max = int(X_train_cla.shape[0] * fattore_test)
        logger.info(f'train -> orig: {X_train_cla.shape[0]:_}, ridotto {ind_feat_train_max:_}')
        X_train_cla = X_train_cla[0:ind_feat_train_max, :]
        y_train_cla = y_train_cla[0:ind_feat_train_max]
        df_indici_train_cla = df_indici_train_cla.iloc[0:ind_feat_train_max]

        ind_feat_val_max = int(X_val_cla.shape[0] * fattore_test)
        logger.info(f'val -> orig: {X_val_cla.shape[0]:_}, ridotto {ind_feat_val_max:_}')
        X_val_cla = X_val_cla[0:ind_feat_val_max, :]
        y_val_cla = y_val_cla[0:ind_feat_val_max]
        df_indici_val_cla = df_indici_val_cla.iloc[0:ind_feat_val_max]

    logger.info('SBILANCIAMENTO DEL TRAINING')
    df_sbil_train = f_printa_sbilanciamento(pd.DataFrame.from_dict({'y_train_cla': y_train_cla}), 'y_train_cla')
    _ = f_printa_sbilanciamento(pd.DataFrame.from_dict({'y_val_cla': y_val_cla}), 'y_val_cla')

    logger.info('NESSUN TUNING DEL CLASSIFICATORE. CREAZIONE DEL CLASSIFICATORE E DEFINIZIONE DEI CALLBACKS')
    
    # # %% ### Studio dei pesi
    # config.read('./config.ini')
    # import matplotlib.pyplot as plt
    # # from sklearn.preprocessing import MinMaxScaler
    # plt.rc('font', family='DejaVu Sans', weight='normal', size=8)
    
    # from funzioni import f_assegna_pesi_training
    
    # beta1 = None
    # pesi_cla = None
    # initial_bias_cla = None
    
    # if config.getboolean('TRAINING-CLA', 'pesi'):
    #     beta1, pesi_cla = f_assegna_pesi_training(config, None, df_osservato_reg_orig, df_indici_train_cla, y_train_cla, df_sbil_train, df_y_train_cla, cla_reg='cla')

    # valori_precipitazione_reg_tradotti_in_cla = df_osservato_reg_orig.iloc[df_indici_train_cla.values.squeeze()]
    # print(pesi_cla)
    # a = pd.DataFrame.from_dict({'pioggia': valori_precipitazione_reg_tradotti_in_cla, 'pesi': pesi_cla})
    # a = a.sort_values('pioggia')
    # a.index = np.arange(len(a))

    # print(a)
    
    # ax = a.plot(y='pioggia', legend=True, style=':')
    # a.plot(y='pesi', ax=ax, style='.', secondary_y=True, legend=True)
    # ax.set_ylabel('pioggia')
    # ax.right_ax.set_ylabel('pesi')
    # titolo = f"studio_pesi_{config.get('TRAINING-CLA', 'metodo_pesi')}_{config.get('TRAINING-CLA', 'sample_o_class_weight')}"
    # if 'forti' in titolo or 'denseweight' in titolo:
    #     titolo = f"{titolo}_esp_{config.get('TRAINING-CLA', 'esp_pesi_cumulata')}"
    # ax.set_title(titolo)
    # plt.savefig(f'{titolo}.png', dpi=300, format='png', bbox_inches='tight')
    
    # plt.show()
    # plt.close()
    # # %%
    
    ###################################################
    
    beta1 = None
    pesi_cla = None
    initial_bias_cla = None
    
    if config.getboolean('TRAINING-CLA', 'pesi'):
        beta1, pesi_cla = f_assegna_pesi_training(config, None, df_osservato_reg_orig, df_indici_train_cla, y_train_cla, df_sbil_train, df_y_train_cla, cla_reg='cla')
    
    ###################################################

    logger.info('CREAZIONE DEL CLASSIFICATORE E DEFINIZIONE DEI CALLBACKS')

    modello_cla = f_modello_rete(X_train_cla.shape[1], config, cla_reg='cla', trainable=True, initial_bias=initial_bias_cla)
    param_fit_cla = f_param_fit(config, pesi_cla, cla_reg='cla')

    lista_callbacks_cla = []

    if config.getboolean('TRAINING-CLA', 'early_stopping'):
        lista_callbacks_cla.append(callbacks.EarlyStopping(**f_param_early_stopping(config, cla_reg='cla')))

    if config.getboolean('TRAINING-CLA', 'reduce_lr'):
        lista_callbacks_cla.append(callbacks.ReduceLROnPlateau(**f_param_reduce_lr(config, cla_reg='cla')))

    if config.getboolean('TRAINING-CLA', 'model_checkpoint'):
        lista_callbacks_cla.append(callbacks.ModelCheckpoint(**f_param_model_checkpoint(config, cartella_output_training_k, cla_reg='cla')))
        
    if config.getboolean('TRAINING-CLA', 'lr_customizzato'):
        f_decrescita_esp_LR_cla = f_learning_rate_customizzato(config, cartella_output_training_k, cla_reg='cla')
        lista_callbacks_cla.append(callbacks.LearningRateScheduler(f_decrescita_esp_LR_cla))

    f_controllo_param_vs_sample(modello_cla, X_train_cla)

    f_plot_TF_model(modello_cla, f'{cartella_output_training_k}/modello_cla', '.')

    logger.info('FIT DEL CLASSIFICATORE')
    _, modello_cla = f_fit_modello(modello_cla, X_train_cla, X_val_cla, y_train_cla, y_val_cla, lista_callbacks_cla, param_fit_cla, cla_reg='cla', cartella_output=cartella_output_training_k, nota=f'fold {k}')
    
    if config.getboolean('TRAINING-CLA', 'model_checkpoint'):
        logger.info('CARICO IL MIGLIORE MODELLO DI CLASSIFICAZIONE TROVATO CON IL CHECKPOINT')
        modello_cla.load_weights(f'{cartella_output_training_k}/model_checkpoint_cla.weights.h5')
        modello_cla.save(f'{cartella_output_training_k}/modello_cla.keras')
    else:
        modello_cla.save(f'{cartella_output_training_k}/modello_cla.keras')
    
    pickle.dump(scaler_cla, open(f'{cartella_output_training_k}/scaler_cla.pkl', 'wb'))

    logger.info('PREDICT DEL CLASSIFICATORE SUL DATASET DI TRAINING + VALIDATION')
    predict_cla_train_val = f_predict_modello(modello_cla, X_train_val_cla)
    
    # # %% ### Studio della ricalibrazione
    # a = pd.DataFrame()
    # a['scalibrata'] = predict_cla_train_val
    # a['Caplin'] = f_ricalibrazione_Caplin(beta1, predict_cla_train_val)
    # a['Temp_scaling'] = f_ricalibrazione_temperature_scaling(predict_cla_train_val, df_osservato_cla)
    
    # a = a.sort_values(by='scalibrata', ascending=True)
    # a.index = np.arange(len(a))
    
    # import matplotlib.pyplot as plt
    # a.plot()
    # plt.show()
    # plt.close()

    # # %%
    
    ###################################################
    
    if config.getboolean('TRAINING-CLA', 'pesi') and config.get('TRAINING-CLA', 'sample_o_class_weight') == 'class_weight' and config.get('TRAINING-CLA', 'metodo_pesi') == 'Caplin_arXiv_2022':
        predict_cla_train_val = f_ricalibrazione_Caplin(beta1, predict_cla_train_val, cartella_output_training_k)

    if config.getboolean('TRAINING-CLA', 'pesi') and config.get('TRAINING-CLA', 'sample_o_class_weight') == 'class_weight' and config.get('TRAINING-CLA', 'metodo_pesi') == 'temperature_scaling':
        predict_cla_train_val = f_ricalibrazione_temperature_scaling(predict_cla_train_val, df_osservato_cla, cartella_output_training_k)

    df_score_soglia_migliore, soglia_migliore = f_cerco_la_soglia_migliore(predict_cla_train_val, df_osservato_cla, config, cartella_output=cartella_output_training_k)

    predict_cla_train_val_con_soglia_migliore = np.where(predict_cla_train_val > soglia_migliore, 1, 0).squeeze()

    df_predict_cla_train_val_con_soglia_migliore = pd.DataFrame(predict_cla_train_val_con_soglia_migliore, index=df_osservato_cla.index, columns=['predict_cla_con_soglia_migliore'])

    logger.info(f'Soglia migliore per il fold {k}: {soglia_migliore}')
    logger.info('CLASSIFICATION REPORT DEL CLASSIFICATORE SUI DATASET DI TRAINING E VALIDATION')
    f_printa_report_cla(df_osservato_cla, predict_cla_train_val_con_soglia_migliore)

    #  ___                        _
    # | _ \___ __ _ _ _ ___ _____(_)___ _ _  ___
    # |   / -_) _` | '_/ -_|_-<_-< / _ \ ' \/ -_)
    # |_|_\___\__, |_| \___/__/__/_\___/_||_\___|
    #         |___/

    logger.info('SELEZIONO GLI ISTANTI SU CUI ALLENARE IL REGRESSORE')
    df_istanti_per_regressore = f_prendo_istanti_per_regressore(config, df_osservato_cla, df_osservato_reg_orig, df_predict_cla_train_val_con_soglia_migliore, df_feature, df_indici)

    logger.info('CREO IL DATASET PER ALLENARE IL REGRESSORE')
    df_osservato_reg = df_osservato_reg_orig.iloc[df_istanti_per_regressore['indici']]
    df_feature_reg   = df_feature.iloc[df_istanti_per_regressore['indici']]

    logger.info('PREPROCESSING PER LA REGRESSIONE')
    dict_train_test_split = f_train_test_split(df_feature_reg, df_osservato_reg, df_istanti_per_regressore['indici'], config)
    df_X_train_reg      = dict_train_test_split['df_X_train']
    df_X_val_reg        = dict_train_test_split['df_X_val']
    df_y_train_reg      = dict_train_test_split['df_y_train']
    df_y_val_reg        = dict_train_test_split['df_y_val']
    df_indici_train_reg = dict_train_test_split['df_indici_train']
    df_indici_val_reg   = dict_train_test_split['df_indici_val']
    del (dict_train_test_split)

    logger.info('APPLICO LO SCALER PER LA REGRESSIONE')
    dict_applica_scaler = f_applica_scaler(df_X_train_reg, df_X_val_reg, df_y_train_reg, df_y_val_reg, config=config, cla_reg='reg')
    X_train_reg  = dict_applica_scaler['X_train']
    X_val_reg    = dict_applica_scaler['X_val']
    y_train_reg  = dict_applica_scaler['y_train']
    y_val_reg    = dict_applica_scaler['y_val']
    scaler_reg   = dict_applica_scaler['scaler_X']
    scaler_y_reg = dict_applica_scaler['scaler_y']
    del (dict_applica_scaler)

    X_train_val_reg = scaler_reg.transform(df_feature_reg)

    ###################################################
    
    pesi_reg = None

    if config.getboolean('TRAINING-REG', 'pesi'):
        _, pesi_reg = f_assegna_pesi_training(config, df_y_train_reg, None, None, None, None, None, cla_reg='reg')

    ###################################################

    logger.info('CREAZIONE DEL REGRESSORE CON I PESI DEL CLASSIFICATORE ALLENATO E DEFINIZIONE DEI CALLBACKS')
    modello_reg = f_modello_rete(X_train_reg.shape[1], config, cla_reg='reg', trainable=config.getboolean('TRAINING-REG', 'train_del_core'))

    if config.getboolean('TRAINING-REG', 'inizializzazione_pesi_dal_classificatore'):
        modello_reg.set_weights(modello_cla.get_weights())
        assert f_confronta_liste_di_array(modello_cla.get_weights(), modello_reg.get_weights())
    else:
        assert not f_confronta_liste_di_array(modello_cla.get_weights(), modello_reg.get_weights())

    param_fit_reg = f_param_fit(config, pesi_reg, cla_reg='reg')

    lista_callbacks_reg = []

    if config.getboolean('TRAINING-REG', 'early_stopping'):
        lista_callbacks_reg.append(callbacks.EarlyStopping(**f_param_early_stopping(config, cla_reg='reg')))

    if config.getboolean('TRAINING-REG', 'reduce_lr'):
        lista_callbacks_reg.append(callbacks.ReduceLROnPlateau(**f_param_reduce_lr(config, cla_reg='reg')))

    if config.getboolean('TRAINING-REG', 'model_checkpoint'):
        lista_callbacks_reg.append(callbacks.ModelCheckpoint(**f_param_model_checkpoint(config, cartella_output_training_k, cla_reg='reg')))

    if config.getboolean('TRAINING-REG', 'lr_customizzato'):
        f_decrescita_esp_LR_reg = f_learning_rate_customizzato(config, cartella_output_training_k, cla_reg='reg')
        lista_callbacks_reg.append(callbacks.LearningRateScheduler(f_decrescita_esp_LR_reg))
        
    f_controllo_param_vs_sample(modello_reg, X_train_reg)

    f_plot_TF_model(modello_reg, f'{cartella_output_training_k}/modello_reg', '.')

    logger.info('FIT DEL REGRESSORE')
    _, modello_reg = f_fit_modello(modello_reg, X_train_reg, X_val_reg, y_train_reg, y_val_reg, lista_callbacks_reg, param_fit_reg, cla_reg='reg', cartella_output=cartella_output_training_k, nota=f'fold {k}')
    
    if config.getboolean('TRAINING-REG', 'model_checkpoint'):
        logger.info('CARICO IL MIGLIORE MODELLO DI REGRESSIONE TROVATO CON IL CHECKPOINT')
        modello_reg.load_weights(f'{cartella_output_training_k}/model_checkpoint_reg.weights.h5')
        modello_reg.save(f'{cartella_output_training_k}/modello_reg.keras')
    else:
        modello_reg.save(f'{cartella_output_training_k}/modello_reg.keras')
        
    pickle.dump(scaler_reg, open(f'{cartella_output_training_k}/scaler_reg.pkl', 'wb'))

    logger.info('PREDICT DEL REGRESSORE SUL DATASET DI TRAINING + VALIDATION')
    predict_reg_train_val = f_predict_modello(modello_reg, X_train_val_reg)

    if config.getboolean('TRAINING-REG', 'scalo_il_target'):
        predict_reg_train_val = scaler_y_reg.inverse_transform(np.reshape(predict_reg_train_val, (predict_reg_train_val.shape[0], 1))).squeeze()
        pickle.dump(scaler_y_reg, open(f'{cartella_output_training_k}/scaler_y_reg.pkl', 'wb'))

    f_printa_errori_reg(df_osservato_reg, predict_reg_train_val, nome_df='df_errori_train_val_reg')


# # # # # # # #   # # # # # # # #   # # # # # # # #
# # # # # # # #   # # # # # # # #   # # # # # # # #
# # # # # # # #   # # # # # # # #   # # # # # # # #


# if config.getboolean('TRAINING-COMMON', 'parallellizza_sui_fold'):
#     pool = multiprocessing.Pool(processes=int(config.get('TRAINING-COMMON', 'numero_fold')))
#     pool.map(f_ciclo_fold, fold_da_ciclare)
#     pool.close()
#     pool.join() # Aspetta che tutti finiscano

# else:
#     ### Ciclo sui fold
#     for k in fold_da_ciclare:
#         f_ciclo_fold(k)

print(f'\n\nDone training.py {id_script}')
