"""Training Ensemble."""

import os
import ast
import time
import pickle
import configparser

import numpy as np
import pandas as pd

from tabulate import tabulate

from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.callbacks import LearningRateScheduler
from tensorflow.keras.utils import set_random_seed
from tensorflow.config.experimental import enable_op_determinism

cartella_repository = os.path.dirname(os.path.realpath('__file__')) # su Spyder funziona ma solo perchè ho impostato a mano la working directory
os.chdir(cartella_repository)

from funzioni import f_log_ciclo_for
from funzioni import f_crea_cartella
from funzioni import f_copia_script_originali
from funzioni import f_bootstrap
from funzioni import f_creazione_df_feature
from funzioni import f_creazione_df_osservati
from funzioni import f_applica_scaler
from funzioni import f_printa_sbilanciamento
from funzioni import f_initial_bias_cla
from funzioni import f_modello_rete
from funzioni import f_param_early_stopping
from funzioni import f_param_reduce_lr
from funzioni import f_learning_rate_customizzato
from funzioni import f_controllo_param_vs_sample
from funzioni import f_fit_modello
from funzioni import f_param_fit
from funzioni import f_predict_modello
from funzioni import f_cerco_la_soglia_migliore
from funzioni import f_errori_classificazione
from funzioni import f_errori_regressione
from funzioni import f_prendo_istanti_per_regressore
from funzioni import f_confronta_liste_di_array
from funzioni import f_cambio_bias_init_reg
from funzioni import f_errori_regressione_train_val

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')

# %% PARAMETRI INIZIALI


print('\n=== training_ens.py ===\n')

# ===
# ======
# ========= CARICO IL FILE config.ini DI QUESTO SCRIPT DI TRAINING

config = configparser.ConfigParser()
config.read('./config.ini')

assert int(config.get('TRAINING', 'numero_ensemble')) % 2 != 0

cartella_dati_processati_per_il_training = config.get('TRAINING', 'cartella_dati_processati_per_il_training')
# regione               = cartella_dati_processati_per_il_training.split('/')[2]
# forecast_lead_time    = cartella_dati_processati_per_il_training.split('/')[3]
# cumulata_da_prevedere = int(cartella_dati_processati_per_il_training.split('/')[4][0])
numero_fold             = int(cartella_dati_processati_per_il_training.split('/')[5].split('_')[-1])
# anno_test             = int(cartella_dati_processati_per_il_training.split('/')[6].split('_')[-1])
modelli_da_usare        = cartella_dati_processati_per_il_training.split('/')[7].split('_')

fold_da_ciclare = range(1, numero_fold + 1)

set_random_seed(int(config.get('COMMON', 'seed')))
enable_op_determinism()

# if len(modelli_da_usare) == 2:
#     coeff_Dense_cla = (np.array(coeff_Dense_cla) * 2).astype(int)
#     coeff_Dense_reg = (np.array(coeff_Dense_reg) * 2).astype(int)

# ===
# ======
# ========= MODALITÀ DI TEST

modalita_test_attiva = True

if os.uname()[1] != 'skaftafell' and 'lenovo' not in os.uname()[1] and modalita_test_attiva:
    modalita_test_attiva = False

if modalita_test_attiva:
    print('\n**************************\n')
    print('   MODALITÀ TEST ATTIVA       ')
    print('\n**************************\n')
    fold_da_ciclare = [1]
    id_script = f'{id_script}_test'
    verbose = 2
    fattore_test = 0.1
    config.set('TRAINING', 'epoche_senza_tuning_cla', '10')
    config.set('TRAINING', 'epoche_senza_tuning_reg', '10')

cartella_output_training = f_crea_cartella(f'./training/training_{id_script}')
f_copia_script_originali(['./config.ini', './training_ens.py', './funzioni.py'], cartella_output_training)

print(f'\nCartella dei file di preprocessing : {cartella_dati_processati_per_il_training}\n')

# =========
# ======
# ===

# https://patorjk.com/software/taag/#p=display&h=0&v=0&f=ANSI%20Regular&t=Regressore%0A%0A%0A%0A

# Per committare dentro Spyder, si possono dare i comandi direttamente nella console
# In [1]: !git status
# In [2]: !git add .
# In [3]: !git commit -m "un commento per il commit"

# %%

print('\nINIZIO DEL CICLO DI TRAINING SUI FOLD\n')

for k in fold_da_ciclare:
# for k in [1]:
    cartella_output_training_k = f_crea_cartella(f'{cartella_output_training}/fold_{k}')

    print('\nCARICAMENTO E PREPROCESSING DEI DATAFRAME DELLE FEATURE DEI MODELLI\n')
    df_feature, df_indici = f_creazione_df_feature(cartella_dati_processati_per_il_training, f'train_k_{k}')

    print('\nESTRAGGO GLI OSSERVATI ELIMINANDOLI DAL DATAFRAME DELLE FEATURE\n')
    df_osservato_reg_orig, df_osservato_cla = f_creazione_df_osservati(df_feature, config)
    
    print('\nPREPROCESSING PER LA CLASSIFICAZIONE\n')
    df_X_train_cla, df_X_val_cla, df_y_train_cla, df_y_val_cla, df_indici_train_cla, df_indici_val_cla = train_test_split(df_feature,
                                                                                                                          df_osservato_cla,
                                                                                                                          df_indici,
                                                                                                                          test_size=0.3,
                                                                                                                          shuffle=True,
                                                                                                                          random_state=int(config.get('COMMON', 'seed')))

    if modalita_test_attiva:
        ind_feat_train_max = int(df_X_train_cla.shape[0] * fattore_test)
        print(f'train -> orig: {df_X_train_cla.shape[0]:_}, ridotto {ind_feat_train_max:_}')
        df_X_train_cla = df_X_train_cla.iloc[0:ind_feat_train_max, :]
        df_y_train_cla = df_y_train_cla.iloc[0:ind_feat_train_max]
        df_indici_train_cla = df_indici_train_cla.iloc[0:ind_feat_train_max]

        ind_feat_val_max = int(df_X_val_cla.shape[0] * fattore_test)
        print(f'val -> orig: {df_X_val_cla.shape[0]:_}, ridotto {ind_feat_val_max:_}')
        df_X_val_cla = df_X_val_cla.iloc[0:ind_feat_val_max, :]
        df_y_val_cla = df_y_val_cla.iloc[0:ind_feat_val_max]
        df_indici_val_cla = df_indici_val_cla.iloc[0:ind_feat_val_max]
        
    print('\nINIZIO DEL CICLO DI TRAINING SUI MEMBRI DELL\'ENSEMBLE\n')

    lista_membri = list(np.arange(int(config.get('TRAINING', 'numero_ensemble'))))
    
    df_previsioni_train_val_ens_cla = pd.DataFrame()
    df_previsioni_train_val_ens_reg = pd.DataFrame()

    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

    # %%
    
    for n_ens in lista_membri:
        
        f_log_ciclo_for([['\n    Fold ', k, fold_da_ciclare], ['membro ', n_ens, lista_membri]])
        
        cartella_output_training_k_ens = f_crea_cartella(f'{cartella_output_training_k}/ens_{n_ens}')

        #  ██████ ██       █████  ███████ ███████ ██ ███████ ██  ██████  █████  ████████  ██████  ██████  ███████ 
        # ██      ██      ██   ██ ██      ██      ██ ██      ██ ██      ██   ██    ██    ██    ██ ██   ██ ██      
        # ██      ██      ███████ ███████ ███████ ██ █████   ██ ██      ███████    ██    ██    ██ ██████  █████   
        # ██      ██      ██   ██      ██      ██ ██ ██      ██ ██      ██   ██    ██    ██    ██ ██   ██ ██      
        #  ██████ ███████ ██   ██ ███████ ███████ ██ ██      ██  ██████ ██   ██    ██     ██████  ██   ██ ███████

        print('\nGENERO IL DATASET BOOTSTRAPPATO PER IL CLASSIFICATORE\n')
        
        dict_dataset_bootstrap_cla = f_bootstrap(df_X_train_cla, df_y_train_cla,
                                                 indici=df_indici_train_cla,
                                                 numero_bootstrap=1,
                                                 seed_iniziale=int(config.get('COMMON', 'seed')) + n_ens)
        
        # pickle.dump(dict_dataset_bootstrap_cla, open(f'{cartella_output_training_k_ens}/dict_dataset_bootstrap_cla.pkl', 'wb'))
        
        ### La chiave per raggiungere i dataset bootstrappati è sempre 0 perché genero un dataset alla volta
        X_train_cla, X_val_cla, y_train_cla, y_val_cla, scaler_cla, _ = f_applica_scaler(dict_dataset_bootstrap_cla[0]['X_IB'], df_X_val_cla, dict_dataset_bootstrap_cla[0]['y_IB'], df_y_val_cla, config=config, cla_reg='cla')
        X_train_val_cla = scaler_cla.transform(df_feature)

        print('\nSBILANCIAMENTO DEL TRAINING\n')
        df_sbil_train = f_printa_sbilanciamento(pd.DataFrame.from_dict({'y_train_cla': y_train_cla}), 'y_train_cla')
        df_sbil_val   = f_printa_sbilanciamento(pd.DataFrame.from_dict({'y_val_cla': y_val_cla}), 'y_val_cla')
    
        # ===================================================================================
        # ===================================================================================
        # ===================================================================================
        
        initial_bias_cla = None
        pesi_cla         = None
        
        if config.getboolean('TRAINING', 'bias_init_cla'):
            initial_bias_cla = f_initial_bias_cla(y_train_cla, config)
    
        modello_cla = f_modello_rete(shape=X_train_cla.shape[1],
                                     f_attivazione_output=config.get('TRAINING', 'f_attivazione_output_cla'),
                                     loss=config.get('TRAINING', 'loss_senza_tuning_cla'),
                                     ottimizzatore=config.get('TRAINING', 'ottimiz_senza_tuning_cla'),
                                     lr=float(config.get('TRAINING', 'lr_senza_tuning_cla')),
                                     ki=None,
                                     nodi_Dense=ast.literal_eval(config.get('TRAINING', 'nodi_Dense_cla')),
                                     coeff_Dense=ast.literal_eval(config.get('TRAINING', 'coeff_Dense_cla')),
                                     coeff_Dropout=[0] * len(ast.literal_eval(config.get('TRAINING', 'coeff_Dense_cla'))),
                                     trainable=True,
                                     initial_bias=initial_bias_cla)
    
        param_fit_cla = f_param_fit(config, pesi_cla, cla_reg='cla')
    
        lista_callbacks_cla = []

        if config.getboolean('TRAINING', 'early_stop_cla'):
            param_early_stopping_cla = f_param_early_stopping(config, cla_reg='cla', verbose=int(config.get('TRAINING', 'verbose')))
            lista_callbacks_cla.append(EarlyStopping(**param_early_stopping_cla))

        if config.getboolean('TRAINING', 'reduce_lr_cla'):
            param_reduce_lr_cla = f_param_reduce_lr(config, cla_reg='cla', verbose=int(config.get('TRAINING', 'verbose')))
            lista_callbacks_cla.append(ReduceLROnPlateau(**param_reduce_lr_cla))

        if config.getboolean('TRAINING', 'decrescita_esp_LR_cla'):
            f_decrescita_esp_LR = f_learning_rate_customizzato(cartella_output_training_k_ens, config, cla_reg='cla')
            lista_callbacks_cla.append(LearningRateScheduler(f_decrescita_esp_LR))
            
        f_controllo_param_vs_sample(modello_cla, X_train_cla)

        print('\nFIT DEL CLASSIFICATORE\n')
        
        history_cla, modello_cla = f_fit_modello(modello_cla, X_train_cla, X_val_cla, np.float32(y_train_cla), np.float32(y_val_cla), lista_callbacks_cla, param_fit_cla,
                                                 cla_reg='cla', cartella_output=cartella_output_training_k_ens, nota=f'fold {k} - ens {n_ens}')
        
        modello_cla.save(f'{cartella_output_training_k_ens}/modello_cla.keras')
        pickle.dump(scaler_cla, open(f'{cartella_output_training_k_ens}/scaler_cla.pkl', 'wb'))

        print('\nPREDICT DEL CLASSIFICATORE SUL DATASET DI TRAINING + VALIDATION\n')
        predict_cla_train_val = f_predict_modello(modello_cla, X_train_val_cla)

        df_score_soglia_migliore, soglia_migliore = f_cerco_la_soglia_migliore(predict_cla_train_val, df_osservato_cla, config, cartella_output=cartella_output_training_k_ens)

        predict_cla_train_val_con_soglia_migliore = np.where(predict_cla_train_val > soglia_migliore, 1, 0).squeeze()

        df_predict_cla_train_val_con_soglia_migliore = pd.DataFrame(predict_cla_train_val_con_soglia_migliore, index=df_osservato_cla.index, columns=['predict_cla_con_soglia_migliore'])

        print(f'\n    Soglia migliore per il membro {n_ens} del fold {k}: {soglia_migliore}\n')

        print('\nCLASSIFICATION REPORT DEL CLASSIFICATORE SUI DATASET DI TRAINING E VALIDATION\n')
        df_report_cla_train_val = pd.DataFrame.from_dict(classification_report(df_osservato_cla.values.squeeze(), predict_cla_train_val_con_soglia_migliore, zero_division=0, output_dict=True, labels=[0, 1])).iloc[:3, :3]
        print(f"Training+Validation:\n{tabulate(df_report_cla_train_val, tablefmt='simple', headers='keys')}\n")
    
        df_previsioni_train_val_ens_cla[f'prob_ens_{n_ens}']   = pd.DataFrame(predict_cla_train_val, index=df_osservato_cla.index, columns=['predict_prob_cla'])
        df_previsioni_train_val_ens_cla[f'soglia_ens_{n_ens}'] = df_predict_cla_train_val_con_soglia_migliore.squeeze()
    
        # ██████  ███████  ██████  ██████  ███████ ███████ ███████  ██████  ██████  ███████ 
        # ██   ██ ██      ██       ██   ██ ██      ██      ██      ██    ██ ██   ██ ██      
        # ██████  █████   ██   ███ ██████  █████   ███████ ███████ ██    ██ ██████  █████   
        # ██   ██ ██      ██    ██ ██   ██ ██           ██      ██ ██    ██ ██   ██ ██      
        # ██   ██ ███████  ██████  ██   ██ ███████ ███████ ███████  ██████  ██   ██ ███████ 

        print('\nSELEZIONO GLI ISTANTI SU CUI ALLENARE IL REGRESSORE\n')
        # df_concat_istanti_per_regressore = pd.concat([df_osservato_cla, df_previsioni_train_val_ens_cla[[f'soglia_ens_{n_ens}']], df_indici], axis=1).dropna()
        df_istanti_per_regressore = f_prendo_istanti_per_regressore(config, df_osservato_cla, df_osservato_reg_orig, df_predict_cla_train_val_con_soglia_migliore, df_feature, df_indici)
    
        print('\nCREO IL DATASET PER ALLENARE IL REGRESSORE\n')
        df_osservato_reg = df_osservato_reg_orig.iloc[df_istanti_per_regressore['indici']]
        df_feature_reg   = df_feature.iloc[df_istanti_per_regressore['indici']]

        print('\nPREPROCESSING PER LA REGRESSIONE\n')
        df_X_train_reg, df_X_val_reg, df_y_train_reg, df_y_val_reg, df_indici_train_reg, df_indici_val_reg = train_test_split(df_feature_reg,
                                                                                                                              df_osservato_reg,
                                                                                                                              df_istanti_per_regressore['indici'],
                                                                                                                              test_size=0.3,
                                                                                                                              shuffle=True,
                                                                                                                              random_state=int(config.get('COMMON', 'seed')))
        
        if modalita_test_attiva and config.get('TRAINING', 'cosa_uso_per_il_regressore_reg') == 'uso_tutto':
            print(f'train -> orig: {df_X_train_reg.shape[0]:_}, ridotto {ind_feat_train_max:_}')
            df_X_train_reg = df_X_train_reg.iloc[0:ind_feat_train_max, :]
            df_y_train_reg = df_y_train_reg.iloc[0:ind_feat_train_max]
            df_indici_train_reg = df_indici_train_reg.iloc[0:ind_feat_train_max]
    
            print(f'val -> orig: {df_X_val_reg.shape[0]:_}, ridotto {ind_feat_val_max:_}')
            df_X_val_reg = df_X_val_reg.iloc[0:ind_feat_val_max, :]
            df_y_val_reg = df_y_val_reg.iloc[0:ind_feat_val_max]
            df_indici_val_reg = df_indici_val_reg.iloc[0:ind_feat_val_max]
        
        print('\nGENERO IL DATASET BOOTSTRAPPATO PER IL REGRESSORE\n')
        
        dict_dataset_bootstrap_reg = f_bootstrap(df_X_train_reg, df_y_train_reg,
                                                 indici=df_indici_train_reg,
                                                 numero_bootstrap=1,
                                                 seed_iniziale=int(config.get('COMMON', 'seed')) + n_ens)
        
        # pickle.dump(dict_dataset_bootstrap_reg, open(f'{cartella_output_training_k_ens}/dict_dataset_bootstrap_reg.pkl', 'wb'))
    
        ### La chiave per raggiungere i dataset bootstrappati è sempre 0 perché genero un dataset alla volta
        X_train_reg, X_val_reg, y_train_reg, y_val_reg, scaler_reg, scaler_y_reg = f_applica_scaler(dict_dataset_bootstrap_reg[0]['X_IB'], df_X_val_reg, dict_dataset_bootstrap_reg[0]['y_IB'], df_y_val_reg, config=config, cla_reg='reg')
        X_train_val_reg = scaler_reg.transform(df_feature_reg)

        # ===================================================================================
        # ===================================================================================
        # ===================================================================================

        pesi_reg             = None
        valore_bias_init_reg = 0
        dove_bias_init_reg   = False

        if config.getboolean('TRAINING', 'bias_init_reg'):
            print(f"\n>>> Bias init per il regressore: {float(config.get('TRAINING', 'valore_bias_init_reg'))} su '{config.get('TRAINING', 'dove_bias_init_reg')}' <<<")
            valore_bias_init_reg = float(config.get('TRAINING', 'valore_bias_init_reg'))
            dove_bias_init_reg   = config.get('TRAINING', 'dove_bias_init_reg')

        modello_reg = f_modello_rete(shape=X_train_reg.shape[1],
                                     f_attivazione_output=config.get('TRAINING', 'f_attivazione_output_reg'),
                                     loss=config.get('TRAINING', 'loss_senza_tuning_reg'),
                                     ottimizzatore=config.get('TRAINING', 'ottimiz_senza_tuning_reg'),
                                     lr=float(config.get('TRAINING', 'lr_senza_tuning_reg')),
                                     ki=None,
                                     nodi_Dense=ast.literal_eval(config.get('TRAINING', 'nodi_Dense_reg')),
                                     coeff_Dense=ast.literal_eval(config.get('TRAINING', 'coeff_Dense_reg')),
                                     coeff_Dropout=[0] * len(ast.literal_eval(config.get('TRAINING', 'coeff_Dense_reg'))),
                                     trainable=config.getboolean('TRAINING', 'train_del_core_del_reg'),
                                     initial_bias=None)

        if config.getboolean('TRAINING', 'inizializzazione_pesi_dal_classificatore_reg'):
            modello_reg.set_weights(modello_cla.get_weights())
            assert f_confronta_liste_di_array(modello_cla.get_weights(), modello_reg.get_weights())
        else:
            assert not f_confronta_liste_di_array(modello_cla.get_weights(), modello_reg.get_weights())

        if config.getboolean('TRAINING', 'bias_init_reg'):
            modello_reg = f_cambio_bias_init_reg(modello_reg, dove_bias_init_reg, valore_bias_init_reg, scaler_y_reg, config)

        param_fit_reg = f_param_fit(config, pesi_reg, cla_reg='reg')

        lista_callbacks_reg = []

        if config.getboolean('TRAINING', 'early_stop_reg'):
            param_early_stopping_reg = f_param_early_stopping(config, cla_reg='reg', verbose=int(config.get('TRAINING', 'verbose')))
            lista_callbacks_reg.append(EarlyStopping(**param_early_stopping_reg))

        if config.getboolean('TRAINING', 'reduce_lr_reg'):
            param_reduce_lr_reg = f_param_reduce_lr(config, cla_reg='reg', verbose=int(config.get('TRAINING', 'verbose')))
            lista_callbacks_reg.append(ReduceLROnPlateau(**param_reduce_lr_reg))

        if config.getboolean('TRAINING', 'decrescita_esp_LR_reg'):
            f_decrescita_esp_LR_reg = f_learning_rate_customizzato(cartella_output_training_k_ens, config, cla_reg='reg')
            lista_callbacks_reg.append(LearningRateScheduler(f_decrescita_esp_LR_reg))

        f_controllo_param_vs_sample(modello_reg, X_train_reg)

        print('\nFIT DEL REGRESSORE\n')
        history_reg, modello_reg = f_fit_modello(modello_reg, X_train_reg, X_val_reg, np.float32(y_train_reg), np.float32(y_val_reg), lista_callbacks_reg, param_fit_reg,
                                                 cla_reg='reg', cartella_output=cartella_output_training_k_ens, nota=f'fold {k} - ens {n_ens}')

        modello_reg.save(f'{cartella_output_training_k_ens}/modello_reg.keras')
        pickle.dump(scaler_reg, open(f'{cartella_output_training_k_ens}/scaler_reg.pkl', 'wb'))

        print('\nPREDICT DEL REGRESSORE SUL DATASET DI TRAINING + VALIDATION\n')
        predict_reg_train     = f_predict_modello(modello_reg, X_train_reg)
        predict_reg_val       = f_predict_modello(modello_reg, X_val_reg)
        predict_reg_train_val = f_predict_modello(modello_reg, X_train_val_reg)

        if config.getboolean('TRAINING', 'scalo_il_target_reg'):
            predict_reg_train     = scaler_y_reg.inverse_transform(np.reshape(predict_reg_train, (predict_reg_train.shape[0], 1))).squeeze()
            predict_reg_val       = scaler_y_reg.inverse_transform(np.reshape(predict_reg_val, (predict_reg_val.shape[0], 1))).squeeze()
            predict_reg_train_val = scaler_y_reg.inverse_transform(np.reshape(predict_reg_train_val, (predict_reg_train_val.shape[0], 1))).squeeze()
            pickle.dump(scaler_y_reg, open(f'{cartella_output_training_k}/scaler_y_reg.pkl', 'wb'))

        _ = f_errori_regressione_train_val(df_osservato_reg_orig, df_indici_train_reg, df_indici_val_reg, df_osservato_reg, predict_reg_train, predict_reg_val, predict_reg_train_val)
    
        df_previsioni_train_val_ens_reg[f'ens_{n_ens}'] = pd.DataFrame(predict_reg_train_val, index=df_osservato_reg.index, columns=['predict_reg'])

        del (modello_cla, modello_reg, dict_dataset_bootstrap_cla, dict_dataset_bootstrap_reg)

    print('\nFINE DEL CICLO SUI MEMBRI DELL\'ENSEMBLE. FACCIO LA MEDIA DI ENSEMBLE PER IL CLASSIFICATORE\n')

    # !!! Vedi /media/daniele/Moria/Regionalizzazione/analisi_risultati_inganno_WS10_T2_RH2_METODO_DEFINITIVO.py perché facevo una cosa che ho chiamato "Media pesata".

    ### Media democratica
    soglia_media_democratica = int(np.ceil(int(config.get('TRAINING', 'numero_ensemble')) / 2))
    df_previsioni_media_democratica_ens_cla = pd.Series(np.where(df_previsioni_train_val_ens_cla[[f'soglia_ens_{x}' for x in lista_membri]].sum(axis=1).values >= soglia_media_democratica, 1, 0), index=df_previsioni_train_val_ens_cla.index)

    ### Media delle probabilità
    df_previsioni_media_prob_ens_cla = df_previsioni_train_val_ens_cla[[f'prob_ens_{x}' for x in lista_membri]].mean(axis=1)
    
    print('\nCLASSIFICATION REPORT DEL CLASSIFICATORE SUI DATASET DI TRAINING E VALIDATION\n')
    df_report_cla_train_val = pd.DataFrame.from_dict(classification_report(df_osservato_cla.values.squeeze(), df_previsioni_media_democratica_ens_cla, zero_division=0, output_dict=True, labels=[0, 1])).iloc[:3, :3]
    print(f"Training+Validation classificatore:\n{tabulate(df_report_cla_train_val, tablefmt='simple', headers='keys')}\n")

    df_previsioni_media_ens_reg = df_previsioni_train_val_ens_reg.mean(axis=1)
    
    print('\nERRORI DEL REGRESSORE SUL DATASET DI TRAINING + VALIDATION\n')
    df_errori_media_ens_reg = f_errori_regressione(df_osservato_reg_orig, df_previsioni_media_ens_reg)
    print(f"Training+Validation regressore:\n{tabulate(df_errori_media_ens_reg, tablefmt='simple', headers='keys')}\n")
    
df_previsioni_train_val_ens_cla.to_csv(f'{cartella_output_training}/df_previsioni_train_val_ens_cla.csv', index=True, header=True, mode='w', na_rep=np.nan)
df_previsioni_train_val_ens_reg.to_csv(f'{cartella_output_training}/df_previsioni_train_val_ens_reg.csv', index=True, header=True, mode='w', na_rep=np.nan)

os.system('paplay ./Positive_daniele.ogg')
os.system('paplay ./Positive_daniele.ogg')

print('\n\nDone training_ens.py')
