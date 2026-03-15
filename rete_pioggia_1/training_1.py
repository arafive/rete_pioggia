"""Training."""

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

from tensorflow.keras.utils import set_random_seed
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.callbacks import LearningRateScheduler
from tensorflow.config.experimental import enable_op_determinism

cartella_repository = os.path.dirname(os.path.realpath('__file__')) # su Spyder funziona ma solo perchè ho impostato a mano la working directory
os.chdir(cartella_repository)

from funzioni import f_log_ciclo_for
from funzioni import f_crea_cartella
from funzioni import f_copia_script_originali
from funzioni import f_creazione_df_feature
from funzioni import f_creazione_df_osservati
from funzioni import f_printa_sbilanciamento
from funzioni import f_creazione_combo_hyperparameter
from funzioni import f_ricalibrazione_Caplin
from funzioni import f_plot_TF_model
from funzioni import f_initial_bias_cla
from funzioni import f_controllo_param_vs_sample
from funzioni import f_predict_modello
from funzioni import f_confronta_liste_di_array
from funzioni import f_applica_scaler
from funzioni import f_bilancia_cla
from funzioni import f_pesi_classi_cla
from funzioni import f_pesi_classi_reg
from funzioni import f_param_fit
from funzioni import f_param_early_stopping
from funzioni import f_param_reduce_lr
from funzioni import f_fit_modello
from funzioni import f_cerco_la_soglia_migliore
from funzioni import f_seleziono_classificatore_migliore
from funzioni import f_prendo_istanti_per_regressore
from funzioni import f_cambio_bias_init_reg
from funzioni import f_tuning_beta1
from funzioni import f_SMOTE
from funzioni import f_learning_rate_customizzato
from funzioni import f_modello_rete
from funzioni import f_usa_LearningRateScheduler
from funzioni import f_seleziono_regressore_migliore
from funzioni import f_errori_classificazione
from funzioni import f_errori_regressione_train_val
from funzioni import SOL

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')
    
# %% PARAMETRI INIZIALI


print('\n=== training.py ===\n')

# ===
# ======
# ========= CARICO IL FILE config.ini DI QUESTO SCRIPT DI TRAINING

config = configparser.ConfigParser()
config.read('./config.ini')

cartella_dati_processati_per_il_training = config.get('TRAINING', 'cartella_dati_processati_per_il_training')
# regione               = cartella_dati_processati_per_il_training.split('/')[2]
# forecast_lead_time    = cartella_dati_processati_per_il_training.split('/')[3]
# cumulata_da_prevedere = int(cartella_dati_processati_per_il_training.split('/')[4][0])
numero_fold             = int(cartella_dati_processati_per_il_training.split('/')[5].split('_')[-1])
# anno_test             = int(cartella_dati_processati_per_il_training.split('/')[6].split('_')[-1])
modelli_da_usare        = cartella_dati_processati_per_il_training.split('/')[7].split('_')

fold_da_ciclare = range(1, numero_fold + 1)

dict_ricerca_parametri_cla = {'batch_size': [1024, 2048],
                              'learning_rate': [5e-2, 1e-3, 5e-4, 1e-4],
                              'optimizer': ['adam'],
                              'kernel_initializer': [None, 'random_normal'],
                              'loss_function': ['binary_crossentropy']}

dict_ricerca_parametri_reg = {'batch_size': [1024, 2048],
                              'learning_rate': [5e-2, 1e-3, 5e-4, 1e-4],
                              'optimizer': ['adam'],
                              'loss_function': ['mse']}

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
    config.set('TRAINING', 'epoche_senza_tuning_cla', '20')
    config.set('TRAINING', 'epoche_senza_tuning_reg', '20')

cartella_output_training = f_crea_cartella(f'./training/training_{id_script}')
f_copia_script_originali(['./config.ini', './training.py', './funzioni.py'], cartella_output_training)

print(f'\nCartella dei file di preprocessing : {cartella_dati_processati_per_il_training}\n')

# =========
# ======
# ===

# https://patorjk.com/software/taag/#p=display&h=0&v=0&f=ANSI%20Regular&t=Regressore%0A%0A%0A%0A

# %%

print('\nINIZIO DEL CICLO DI TRAINING SUI FOLD\n')

for k in fold_da_ciclare:
    f_log_ciclo_for([['\n    Fold ', k, list(fold_da_ciclare)]])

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

    if config.getboolean('TRAINING', 'bilancia_cla'):
        df_X_train_cla, df_y_train_cla, df_indici_train_cla = f_bilancia_cla(df_X_train_cla, df_y_train_cla, df_indici_train_cla, config)
    
    if config.getboolean('TRAINING', 'usa_SMOTE_cla'):
        df_X_train_cla, df_y_train_cla = f_SMOTE(df_X_train_cla, df_y_train_cla, config)
        
    # if config.getboolean('TRAINING', 'usa_TomekLinks_cla'):
    #     TODO forse funziona ma ci sta una vita a finire.
    #     print(f'Lunghezza originaria: {len(df_y_train_cla)}, conteggio originario: {Counter(df_y_train_cla)}')
    #     istanza_tomeklinks = imblearn.under_sampling.TomekLinks(sampling_strategy='majority')
    #     df_X_train_cla, df_y_train_cla = istanza_tomeklinks.fit_resample(df_X_train_cla, df_y_train_cla)
    #     print(f'Lunghezza finale: {len(df_y_train_cla)}, conteggio finale: {Counter(df_y_train_cla)}')
    #     sss

    X_train_cla, X_val_cla, y_train_cla, y_val_cla, scaler_cla, _ = f_applica_scaler(df_X_train_cla, df_X_val_cla, df_y_train_cla, df_y_val_cla, config=config, cla_reg='cla')
    X_train_val_cla = scaler_cla.transform(df_feature)

    if modalita_test_attiva:
        ind_feat_train_max = int(X_train_cla.shape[0] * fattore_test)
        print(f'train -> orig: {X_train_cla.shape[0]:_}, ridotto {ind_feat_train_max:_}')
        X_train_cla = X_train_cla[0:ind_feat_train_max, :]
        y_train_cla = y_train_cla[0:ind_feat_train_max]
        df_indici_train_cla = df_indici_train_cla.iloc[0:ind_feat_train_max]

        ind_feat_val_max = int(X_val_cla.shape[0] * fattore_test)
        print(f'val -> orig: {X_val_cla.shape[0]:_}, ridotto {ind_feat_val_max:_}')
        X_val_cla = X_val_cla[0:ind_feat_val_max, :]
        y_val_cla = y_val_cla[0:ind_feat_val_max]
        df_indici_val_cla = df_indici_val_cla.iloc[0:ind_feat_val_max]

    print('\nSBILANCIAMENTO DEL TRAINING\n')
    df_sbil_train = f_printa_sbilanciamento(pd.DataFrame.from_dict({'y_train_cla': y_train_cla}), 'y_train_cla')
    df_sbil_val   = f_printa_sbilanciamento(pd.DataFrame.from_dict({'y_val_cla': y_val_cla}), 'y_val_cla')

    # %%
    #  ██████ ██       █████  ███████ ███████ ██ ███████ ██  ██████  █████  ████████  ██████  ██████  ███████ 
    # ██      ██      ██   ██ ██      ██      ██ ██      ██ ██      ██   ██    ██    ██    ██ ██   ██ ██      
    # ██      ██      ███████ ███████ ███████ ██ █████   ██ ██      ███████    ██    ██    ██ ██████  █████   
    # ██      ██      ██   ██      ██      ██ ██ ██      ██ ██      ██   ██    ██    ██    ██ ██   ██ ██      
    #  ██████ ███████ ██   ██ ███████ ███████ ██ ██      ██  ██████ ██   ██    ██     ██████  ██   ██ ███████

    if config.get('TRAINING', 'riuso_un_classificatore') == 'NO':
        print("\n'riuso_un_classificatore' = NO, ALLENO UN NUOVO CLASSIFICATORE\n")

        pesi_cla         = None
        beta_1           = None
        initial_bias_cla = None

        if config.getboolean('TRAINING', 'pesi_classi_cla'):
            # !!! Siccome qui entra "df_inici_train_cla", se uso SMOTE non so bene cosa possa succedere...
            # dovrei sostituire "df_inici_train_cla" con qualcosa che dipensa direttamente da "df_X_train_cla"
            # No, devo fare in modo che siano ridefinite le cumulate di regressione quando faccio lo SMOTE

            if config.getboolean('TRAINING', 'usa_SMOTE_cla'):
                raise Exception('NON POSSO FARLO con \'usa_SMOTE_cla\', DEVO PRIMA SISTEMARE LA PROCEDURA.')
                
            beta_1, pesi_cla = f_pesi_classi_cla(df_osservato_reg_orig, df_indici_train_cla, y_train_cla, df_sbil_train, df_y_train_cla, config)

        if config.getboolean('TRAINING', 'bias_init_cla'):
            initial_bias_cla = f_initial_bias_cla(y_train_cla, config)

        if config.getboolean('TRAINING', 'usa_LearningRateScheduler_cla'):
            # Serve solo per cercare "a vista" il LR ottimale perché non è semplice e sicuro da mettere operativo
            f_usa_LearningRateScheduler(X_train_cla, X_val_cla, y_train_cla, y_val_cla, cartella_output_training_k, cla_reg='cla',
                                        config=config, andamento_lr='lineare', init_bias=initial_bias_cla, pesi=pesi_cla)

        # ===================================================================================
        # ===================================================================================
        # ===================================================================================

        if config.getboolean('TRAINING', 'tuning_cla'):
            print('\nENTRO NEL CICLO DI TUNING PER IL CLASSIFICATORE\n')
            cartella_k_tuning = f_crea_cartella(f'{cartella_output_training_k}/tuning_cla')

            print('\nCREO LA LISTA DELLE COMBINAZIONI DEGLI HYPER PARAMETER\n')
            lista_dict_combinazioni = f_creazione_combo_hyperparameter(dict_ricerca_parametri_cla)
            dict_risultati_tunining = {}

            for n_combo, dict_combo in enumerate(lista_dict_combinazioni):
                
                f_log_ciclo_for([['  Combinazione ', n_combo, list(np.arange(len(lista_dict_combinazioni)))]])
                print(f"\n{tabulate(pd.DataFrame.from_dict(dict_combo, orient='index'))}")

                cartella_k_tuning_combo = f_crea_cartella(f'{cartella_k_tuning}/combo_{n_combo}')

                print('\nCREAZIONE DEL CLASSIFICATORE E DEFINIZIONE DEI CALLBACKS\n')

                modello_cla = f_modello_rete(shape=X_train_cla.shape[1],
                                           f_attivazione_output=config.get('TRAINING', 'f_attivazione_output_cla'),
                                           loss=dict_combo['loss_function'],
                                           ottimizzatore=dict_combo['optimizer'],
                                           lr=dict_combo['learning_rate'],
                                           ki=dict_combo['kernel_initializer'],
                                           nodi_Dense=ast.literal_eval(config.get('TRAINING', 'nodi_Dense_cla')),
                                           coeff_Dense=ast.literal_eval(config.get('TRAINING', 'coeff_Dense_cla')),
                                           coeff_Dropout=ast.literal_eval(config.get('TRAINING', 'coeff_Dropout_cla')),
                                           trainable=True,
                                           initial_bias=initial_bias_cla)

                param_fit_cla = f_param_fit(config, pesi_cla, cla_reg='cla', dict_combo=dict_combo)

                lista_callbacks_cla = []

                if config.getboolean('TRAINING', 'early_stop_cla'):
                    param_early_stopping_cla = f_param_early_stopping(config, cla_reg='cla', verbose=int(config.get('TRAINING', 'verbose')))
                    lista_callbacks_cla.append(EarlyStopping(**param_early_stopping_cla))

                if config.getboolean('TRAINING', 'reduce_lr_cla'):
                    param_reduce_lr_cla = f_param_reduce_lr(config, cla_reg='cla', verbose=int(config.get('TRAINING', 'verbose')), dict_combo=dict_combo)
                    lista_callbacks_cla.append(ReduceLROnPlateau(**param_reduce_lr_cla))

                if config.getboolean('TRAINING', 'decrescita_esp_LR_cla'):
                    f_decrescita_esp_LR_cla = f_learning_rate_customizzato(cartella_k_tuning_combo, config, cla_reg='cla')
                    lista_callbacks_cla.append(LearningRateScheduler(f_decrescita_esp_LR_cla))

                f_controllo_param_vs_sample(modello_cla, X_train_cla)

                print('\nFIT DEL CLASSIFICATORE\n')
                history_cla, modello_cla = f_fit_modello(modello_cla, X_train_cla, X_val_cla, np.float32(y_train_cla), np.float32(y_val_cla), lista_callbacks_cla, param_fit_cla,
                                                         cla_reg='cla', cartella_output=cartella_k_tuning_combo, nota=f'fold {k}')
                
                modello_cla.save(f'{cartella_k_tuning_combo}/modello_cla.keras')
                pickle.dump(scaler_cla, open(f'{cartella_k_tuning_combo}/scaler_cla.pkl', 'wb'))

                print('\nPREDICT DEL CLASSIFICATORE SUL DATASET DI TRAINING + VALIDATION\n')
                predict_cla_train_val = f_predict_modello(modello_cla, X_train_val_cla)
    
                if config.getboolean('TRAINING', 'pesi_classi_cla') and config.get('TRAINING', 'class_weight') == 'class_weight' and config.get('TRAINING', 'metodo_pesi_cla') == 'Caplin_arXiv_2022':
                    predict_cla_train_val = f_ricalibrazione_Caplin(beta_1, predict_cla_train_val, cartella_k_tuning_combo)

                df_score_soglia_migliore, soglia_migliore = f_cerco_la_soglia_migliore(predict_cla_train_val, df_osservato_cla, config, cartella_output=cartella_k_tuning_combo)

                predict_cla_train_val_con_soglia_migliore = np.where(predict_cla_train_val > soglia_migliore, 1, 0).squeeze()

                df_predict_cla_train_val_con_soglia_migliore = pd.DataFrame(predict_cla_train_val_con_soglia_migliore, index=df_osservato_cla.index, columns=['predict_cla_con_soglia_migliore'])

                print(f'\n    Soglia migliore per il fold {k}: {soglia_migliore}\n')

                print('\nCLASSIFICATION REPORT DEL CLASSIFICATORE SUI DATASET DI TRAINING E VALIDATION\n')
                df_report_cla_train_val = pd.DataFrame.from_dict(classification_report(df_osservato_cla.values.squeeze(), predict_cla_train_val_con_soglia_migliore, zero_division=0, output_dict=True, labels=[0, 1])).iloc[:3, :3]
                print(f"Training+Validation:\n{tabulate(df_report_cla_train_val, tablefmt='simple', headers='keys')}\n")

                dict_risultati_tunining[n_combo] = {'dict_combo': pd.DataFrame.from_dict(dict_combo, orient='index'),
                                                    'soglia_migliore': soglia_migliore,
                                                    'df_score_soglia_migliore': df_score_soglia_migliore,
                                                    'history_cla': pd.DataFrame(history_cla.history),
                                                    'df_report_cla_val_train': df_report_cla_train_val,
                                                    'beta_1': pd.DataFrame(beta_1, index=[0], columns=['beta_1'])}
                     
            print('\nFINE DEL CICLO DI TUNING. SELEZIONO IL MODELLO MIGLIORE\n')
            modello_cla, df_predict_cla_con_soglia_migliore = f_seleziono_classificatore_migliore(ast.literal_eval(config.get('TRAINING', 'modo_sel_modello_cla')), dict_risultati_tunining, cartella_output_training_k, X_train_val_cla, df_osservato_cla)

        else:
            print('\nNESSUN TUNING DEL CLASSIFICATORE. CREAZIONE DEL CLASSIFICATORE E DEFINIZIONE DEI CALLBACKS\n')

            modello_cla = f_modello_rete(shape=X_train_cla.shape[1],
                                         f_attivazione_output=config.get('TRAINING', 'f_attivazione_output_cla'),
                                         loss=config.get('TRAINING', 'loss_senza_tuning_cla'),
                                         ottimizzatore=config.get('TRAINING', 'ottimiz_senza_tuning_cla'),
                                         lr=float(config.get('TRAINING', 'lr_senza_tuning_cla')),
                                         ki=None,
                                         nodi_Dense=ast.literal_eval(config.get('TRAINING', 'nodi_Dense_cla')),
                                         coeff_Dense=ast.literal_eval(config.get('TRAINING', 'coeff_Dense_cla')),
                                         coeff_Dropout=ast.literal_eval(config.get('TRAINING', 'coeff_Dropout_cla')),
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
                f_decrescita_esp_LR = f_learning_rate_customizzato(cartella_output_training_k, config, cla_reg='cla')
                lista_callbacks_cla.append(LearningRateScheduler(f_decrescita_esp_LR))
                
            f_controllo_param_vs_sample(modello_cla, X_train_cla)

            f_plot_TF_model(modello_cla, f'{cartella_output_training_k}/modello_cla', '.')

            print('\nFIT DEL CLASSIFICATORE\n')
            
            if config.getboolean('TRAINING', 'pesi_classi_cla') and config.getboolean('TRAINING', 'tuning_Caplin_cla'):
                print('\nTUNING DI BETA1\n')

                assert config.get('TRAINING', 'modo_peso_classi_cla') == 'class_weight'
                assert config.get('TRAINING', 'metodo_pesi_cla') == 'Caplin_arXiv_2022'

                cartella_tuning_Caplin = f_crea_cartella(f'{cartella_output_training_k}/tuning_beta_1')
                
                modello_cla, scaler_cla, beta_1 = f_tuning_beta1(config, beta_1, cartella_tuning_Caplin, X_train_cla, X_val_cla, y_train_cla, y_val_cla, initial_bias_cla, lista_callbacks_cla, param_fit_cla, scaler_cla, X_train_val_cla, df_osservato_cla, cartella_tuning_Caplin, cartella_output_training_k)

            else:
                history_cla, modello_cla = f_fit_modello(modello_cla, X_train_cla, X_val_cla, np.float32(y_train_cla), np.float32(y_val_cla), lista_callbacks_cla, param_fit_cla,
                                                         cla_reg='cla', cartella_output=cartella_output_training_k, nota=f'fold {k}')

            modello_cla.save(f'{cartella_output_training_k}/modello_cla.keras')
            pickle.dump(scaler_cla, open(f'{cartella_output_training_k}/scaler_cla.pkl', 'wb'))

            print('\nPREDICT DEL CLASSIFICATORE SUL DATASET DI TRAINING + VALIDATION\n')
            predict_cla_train_val = f_predict_modello(modello_cla, X_train_val_cla)

            if config.getboolean('TRAINING', 'pesi_classi_cla') and config.get('TRAINING', 'modo_peso_classi_cla') == 'class_weight' and config.get('TRAINING', 'metodo_pesi_cla') == 'Caplin_arXiv_2022':
                predict_cla_train_val = f_ricalibrazione_Caplin(beta_1, predict_cla_train_val, cartella_output_training_k)

            df_score_soglia_migliore, soglia_migliore = f_cerco_la_soglia_migliore(predict_cla_train_val, df_osservato_cla, config, cartella_output=cartella_output_training_k)

            predict_cla_train_val_con_soglia_migliore = np.where(predict_cla_train_val > soglia_migliore, 1, 0).squeeze()

            df_predict_cla_train_val_con_soglia_migliore = pd.DataFrame(predict_cla_train_val_con_soglia_migliore, index=df_osservato_cla.index, columns=['predict_cla_con_soglia_migliore'])

            print(f'\n    Soglia migliore per il fold {k}: {soglia_migliore}\n')

            print('\nCLASSIFICATION REPORT DEL CLASSIFICATORE SUI DATASET DI TRAINING E VALIDATION\n')
            df_report_cla_train_val = pd.DataFrame.from_dict(classification_report(df_osservato_cla.values.squeeze(), predict_cla_train_val_con_soglia_migliore, zero_division=0, output_dict=True, labels=[0, 1])).iloc[:3, :3]
            print(f"Training+Validation:\n{tabulate(df_report_cla_train_val, tablefmt='simple', headers='keys')}\n")

    else:
        cartella_classificatore_pretrainato = f"./training/training_{config.get('TRAINING', 'riuso_un_classificatore')}"
        print(f'\nCARICO IL MODELLO PRE-TRAINATO DA {cartella_classificatore_pretrainato}\n')

        os.system(f'cp -r {cartella_classificatore_pretrainato}/fold_* {cartella_output_training}/.')

        config_cla_pretrainato = configparser.ConfigParser()
        config_cla_pretrainato.read(f'{cartella_classificatore_pretrainato}/config.ini')

        modello_cla = load_model(f'{cartella_classificatore_pretrainato}/fold_{k}/modello_cla.keras', custom_objects={'SOL_': SOL, 'dice_loss': f_modello_rete})
        soglia_migliore = pd.read_csv(f'{cartella_classificatore_pretrainato}/fold_{k}/df_soglia_migliore.csv', index_col=0).loc[0, 'soglia_migliore']
        predict_cla_train_val = f_predict_modello(modello_cla, X_train_val_cla)

        if (
            config_cla_pretrainato.getboolean('TRAINING', 'pesi_classi_cla') and
            config_cla_pretrainato.get('TRAINING', 'modo_peso_classi_cla') == 'class_weight' and
            config_cla_pretrainato.get('TRAINING', 'metodo_pesi_cla') == 'Caplin_arXiv_2022'
            ):

            beta_1 = len(df_y_train_cla[df_y_train_cla == 0]) / len(df_y_train_cla)

            try:
                if config_cla_pretrainato.get('TRAINING', 'tuning_Caplin_cla'):
                    beta_1 = pd.read_csv(f'{cartella_classificatore_pretrainato}/fold_{k}/df_beta_1.csv', index_col=0).loc[0, 'beta_1']
            except NameError:
                pass

            if config_cla_pretrainato.getboolean('TRAINING', 'pesi_classi_cla') and config_cla_pretrainato.get('TRAINING', 'class_weight') == 'class_weight' and config_cla_pretrainato.get('TRAINING', 'metodo_pesi_cla') == 'Caplin_arXiv_2022':
                predict_cla_train_val = f_ricalibrazione_Caplin(beta_1, predict_cla_train_val, cartella_output_training_k)

        predict_cla_train_val_con_soglia_migliore = np.where(predict_cla_train_val > soglia_migliore, 1, 0).squeeze()
        df_predict_cla_train_val_con_soglia_migliore = pd.DataFrame(predict_cla_train_val_con_soglia_migliore, index=df_osservato_cla.index, columns=['predict_cla_con_soglia_migliore'])

    # %%
    # ██████  ███████  ██████  ██████  ███████ ███████ ███████  ██████  ██████  ███████ 
    # ██   ██ ██      ██       ██   ██ ██      ██      ██      ██    ██ ██   ██ ██      
    # ██████  █████   ██   ███ ██████  █████   ███████ ███████ ██    ██ ██████  █████   
    # ██   ██ ██      ██    ██ ██   ██ ██           ██      ██ ██    ██ ██   ██ ██      
    # ██   ██ ███████  ██████  ██   ██ ███████ ███████ ███████  ██████  ██   ██ ███████ 

    print('\nSELEZIONO GLI ISTANTI SU CUI ALLENARE IL REGRESSORE\n')
    df_istanti_per_regressore = f_prendo_istanti_per_regressore(config, df_osservato_cla, df_osservato_reg_orig, df_predict_cla_train_val_con_soglia_migliore, df_feature, df_indici)
    
    ### ORIGINALE
    # df_concat_istanti_per_regressore = pd.concat([df_osservato_cla, df_predict_cla_train_val_con_soglia_migliore, df_indici], axis=1).dropna() # non ci sarebbe bisogno del dropna()
    # df_istanti_per_regressore = f_prendo_istanti_per_regressore(config, df_osservato_cla, df_concat_istanti_per_regressore)

    print('\nCREO IL DATASET PER ALLENARE IL REGRESSORE\n')
    df_osservato_reg = df_osservato_reg_orig.iloc[df_istanti_per_regressore['indici']]
    df_feature_reg   = df_feature.iloc[df_istanti_per_regressore['indici']]

    if (
            not (config.get('TRAINING', 'cosa_uso_per_il_regressore_reg') in ['TP_50+Random_TN_50', 'uso_tutto'] or config.get('TRAINING', 'cosa_uso_per_il_regressore_reg').startswith('percentili'))
            and not config.getboolean('TRAINING', 'tuning_reg')
        ):
        assert df_osservato_reg.min() > 0

    print('\nPREPROCESSING PER LA REGRESSIONE\n')
    df_X_train_reg, df_X_val_reg, df_y_train_reg, df_y_val_reg, df_indici_train_reg, df_indici_val_reg = train_test_split(df_feature_reg,
                                                                                                                          df_osservato_reg,
                                                                                                                          df_istanti_per_regressore['indici'],
                                                                                                                          test_size=0.3,
                                                                                                                          shuffle=True,
                                                                                                                          random_state=int(config.get('COMMON', 'seed')))

    X_train_reg, X_val_reg, y_train_reg, y_val_reg, scaler_reg, scaler_y_reg = f_applica_scaler(df_X_train_reg, df_X_val_reg, df_y_train_reg, df_y_val_reg, config=config, cla_reg='reg')
    X_train_val_reg = scaler_reg.transform(df_feature_reg)

    # ===================================================================================
    # ===================================================================================
    # ===================================================================================

    pesi_reg             = None
    valore_bias_init_reg = 0
    dove_bias_init_reg   = False

    if config.getboolean('TRAINING', 'pesi_cumulate_reg'):
        pesi_reg = f_pesi_classi_reg(config, df_y_train_reg)
        
    if config.getboolean('TRAINING', 'bias_init_reg'):
        print(f"\n>>> Bias init per il regressore: {float(config.get('TRAINING', 'valore_bias_init_reg'))} su '{config.get('TRAINING', 'dove_bias_init_reg')}' <<<")
        valore_bias_init_reg = float(config.get('TRAINING', 'valore_bias_init_reg'))
        dove_bias_init_reg   = config.get('TRAINING', 'dove_bias_init_reg')

    if config.getboolean('TRAINING', 'usa_LearningRateScheduler_reg'):
        f_usa_LearningRateScheduler(X_train_reg, X_val_reg, y_train_reg, y_val_reg, cartella_output_training_k, cla_reg='reg',
                                    config=config, andamento_lr='lineare', init_bias=valore_bias_init_reg, pesi=pesi_reg, modello_cla=modello_cla)

    # ===================================================================================
    # ===================================================================================
    # ===================================================================================

    if config.getboolean('TRAINING', 'tuning_reg'):
        print('\nENTRO NEL CICLO DI TUNING PER IL REGRESSORE\n')
        cartella_k_tuning = f_crea_cartella(f'{cartella_output_training_k}/tuning_reg')

        lista_dict_combinazioni = f_creazione_combo_hyperparameter(dict_ricerca_parametri_reg)
        dict_risultati_tunining = {}

        for n_combo, dict_combo in enumerate(lista_dict_combinazioni):
            f_log_ciclo_for([['  Combinazione ', n_combo, list(np.arange(len(lista_dict_combinazioni)))]])
            print(f"\n{tabulate(pd.DataFrame.from_dict(dict_combo, orient='index'))}")

            cartella_k_tuning_combo = f_crea_cartella(f'{cartella_k_tuning}/combo_{n_combo}')

            print('\nCREAZIONE DEL REGRESSORE CON I PESI DEL CLASSIFICATORE ALLENATO E DEFINIZIONE DEI CALLBACKS\n')

            modello_reg = f_modello_rete(shape=X_train_reg.shape[1],
                                       f_attivazione_output=config.get('TRAINING', 'f_attivazione_output_reg'),
                                       loss=dict_combo['loss_function'],
                                       ottimizzatore=dict_combo['optimizer'],
                                       lr=dict_combo['learning_rate'],
                                       ki=None,
                                       nodi_Dense=ast.literal_eval(config.get('TRAINING', 'nodi_Dense_reg')),
                                       coeff_Dense=ast.literal_eval(config.get('TRAINING', 'coeff_Dense_reg')),
                                       coeff_Dropout=ast.literal_eval(config.get('TRAINING', 'coeff_Dropout_reg')),
                                       trainable=config.getboolean('TRAINING', 'train_del_core_del_reg'),
                                       initial_bias=None)

            if config.getboolean('TRAINING', 'inizializzazione_pesi_dal_classificatore_reg'):
                modello_reg.set_weights(modello_cla.get_weights())
                assert f_confronta_liste_di_array(modello_cla.get_weights(), modello_reg.get_weights())
            else:
                assert not f_confronta_liste_di_array(modello_cla.get_weights(), modello_reg.get_weights())

            if config.getboolean('TRAINING', 'bias_init_reg'):
                modello_reg = f_cambio_bias_init_reg(modello_reg, dove_bias_init_reg, valore_bias_init_reg, scaler_y_reg, config)

            param_fit_reg = f_param_fit(config, pesi_reg, cla_reg='reg', dict_combo=dict_combo)

            lista_callbacks_reg = []

            if config.getboolean('TRAINING', 'early_stop_reg'):
                param_early_stopping_reg = f_param_early_stopping(config, cla_reg='reg', verbose=int(config.get('TRAINING', 'verbose')))
                lista_callbacks_reg.append(EarlyStopping(**param_early_stopping_reg))

            if config.getboolean('TRAINING', 'reduce_lr_reg'):
                param_reduce_lr_reg = f_param_reduce_lr(config, cla_reg='reg', verbose=int(config.get('TRAINING', 'verbose')), dict_combo=dict_combo)
                lista_callbacks_reg.append(ReduceLROnPlateau(**param_reduce_lr_reg))

            if config.getboolean('TRAINING', 'decrescita_esp_LR_reg'):
                f_decrescita_esp_LR_reg = f_learning_rate_customizzato(cartella_k_tuning_combo, config, cla_reg='reg')
                lista_callbacks_reg.append(LearningRateScheduler(f_decrescita_esp_LR_reg))

            f_controllo_param_vs_sample(modello_reg, X_train_reg)

            print('\nFIT DEL REGRESSORE\n')
            history_reg, modello_reg = f_fit_modello(modello_reg, X_train_reg, X_val_reg, y_train_reg, y_val_reg, lista_callbacks_reg, param_fit_reg, cla_reg='reg', cartella_output=cartella_k_tuning_combo, k=k)

            modello_reg.save(f'{cartella_k_tuning_combo}/modello_reg.keras')
            pickle.dump(scaler_reg, open(f'{cartella_k_tuning_combo}/scaler_reg.pkl', 'wb'))

            print('\nPREDICT DEL REGRESSORE SUL DATASET DI TRAINING + VALIDATION\n')
            predict_reg_train     = f_predict_modello(modello_reg, X_train_reg)
            predict_reg_val       = f_predict_modello(modello_reg, X_val_reg)
            predict_reg_train_val = f_predict_modello(modello_reg, X_train_val_reg)

            if config.getboolean('TRAINING', 'scalo_il_target_reg'):
                predict_reg_train     = scaler_y_reg.inverse_transform(np.reshape(predict_reg_train, (predict_reg_train.shape[0], 1))).squeeze()
                predict_reg_val       = scaler_y_reg.inverse_transform(np.reshape(predict_reg_val, (predict_reg_val.shape[0], 1))).squeeze()
                predict_reg_train_val = scaler_y_reg.inverse_transform(np.reshape(predict_reg_train_val, (predict_reg_train_val.shape[0], 1))).squeeze()
                pickle.dump(scaler_y_reg, open(f'{cartella_output_training_k}/scaler_y_reg.pkl', 'wb'))

            df_errori_train_val_reg = f_errori_regressione_train_val(df_osservato_reg_orig, df_indici_train_reg, df_indici_val_reg, df_osservato_reg, predict_reg_train, predict_reg_val, predict_reg_train_val)

            dict_risultati_tunining[n_combo] = {'dict_combo': pd.DataFrame.from_dict(dict_combo, orient='index'),
                                                'df_errori_train_val_reg': df_errori_train_val_reg,
                                                'history_reg': pd.DataFrame(history_reg.history),
                                                'df_errori_train_val_reg': df_errori_train_val_reg}
            
        print('\nFINE DEL CICLO DI TUNING. SELEZIONO IL MODELLO MIGLIORE\n')
        modello_reg = f_seleziono_regressore_migliore(ast.literal_eval(config.get('TRAINING', 'modo_sel_modello_reg')), dict_risultati_tunining, cartella_output_training_k)
        # NON RICALCOLO DI NUOVO GLI ERRORI COME QUANDO TROVO IL MIGLIOR MODELLO DI CLASSIFICAZIONE. NON SERVE.

    else:
        print('\nCREAZIONE DEL REGRESSORE CON I PESI DEL CLASSIFICATORE ALLENATO E DEFINIZIONE DEI CALLBACKS\n')
        
        modello_reg = f_modello_rete(shape=X_train_reg.shape[1],
                                   f_attivazione_output=config.get('TRAINING', 'f_attivazione_output_reg'),
                                   loss=config.get('TRAINING', 'loss_senza_tuning_reg'),
                                   ottimizzatore=config.get('TRAINING', 'ottimiz_senza_tuning_reg'),
                                   lr=float(config.get('TRAINING', 'lr_senza_tuning_reg')),
                                   ki=None,
                                   nodi_Dense=ast.literal_eval(config.get('TRAINING', 'nodi_Dense_reg')),
                                   coeff_Dense=ast.literal_eval(config.get('TRAINING', 'coeff_Dense_reg')),
                                   coeff_Dropout=ast.literal_eval(config.get('TRAINING', 'coeff_Dropout_reg')),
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
            f_decrescita_esp_LR_reg = f_learning_rate_customizzato(cartella_output_training_k, config, cla_reg='reg')
            lista_callbacks_reg.append(LearningRateScheduler(f_decrescita_esp_LR_reg))

        f_controllo_param_vs_sample(modello_reg, X_train_reg)

        f_plot_TF_model(modello_reg, f'{cartella_output_training_k}/modello_reg', '.')

        print('\nFIT DEL REGRESSORE\n')
        history_reg, modello_reg = f_fit_modello(modello_reg, X_train_reg, X_val_reg, y_train_reg, y_val_reg, lista_callbacks_reg, param_fit_reg,
                                                 cla_reg='reg', cartella_output=cartella_output_training_k, nota=f'fold {k}')

        modello_reg.save(f'{cartella_output_training_k}/modello_reg.keras')
        pickle.dump(scaler_reg, open(f'{cartella_output_training_k}/scaler_reg.pkl', 'wb'))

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

os.system('paplay ./Positive_daniele.ogg')
os.system('paplay ./Positive_daniele.ogg')

print('\n\nDone training.py')
