
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0 = DEBUG, 1 = INFO, 2 = WARNING, 3 = ERROR
os.environ['TF_XLA_FLAGS'] = '--xla_disable_eager_execution'

import sys
import ast
import math
import pickle
import logging
import configparser

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tabulate import tabulate

from datetime import timedelta

from scipy.special import expit
from scipy.optimize import minimize

from denseweight import DenseWeight

from tensorflow.keras import layers
from tensorflow.keras import models
from tensorflow.keras import losses
from tensorflow.keras import metrics
from tensorflow.keras import optimizers
from tensorflow.keras.utils import model_to_dot

from sklearn.metrics import average_precision_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import fbeta_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from sklearn.model_selection import train_test_split


def f_logger(livello_minimo='INFO'):
    """Crea un logger per stampare log colorati sul terminale e normali su un file di log."""
    # https://betterstack.com/community/guides/logging/how-to-start-logging-with-python/

    levelname_completo = True # se è True allora verrà "info" oppure "INFO", altrimenti "I"
    numero_formato = 2 # 1, 2
    ### 1. --> INFO     | 2025-01-02 11:10:05.706 | studio_logging.py:146  | 1169383 >>> Informazioni generali su cosa sta facendo il programma.
    ### 2. --> 2025-01-02 11:07:14.359   info       studio_logging.py:146    1169027   Informazioni generali su cosa sta facendo il programma.

    resetta_colore = '\033[0m'
    dict_colori = {
        'DEBUG': '\033[3;36m',    # Ciano, 3; vuol dire italic
        'INFO': '\033[32m',       # Verde
        'WARNING': '\033[5;33m',  # Giallo, 5; vuol dire che lampeggia
        'ERROR': '\033[1;31m',     # Rosso, 1; vuol dire bold
        'CRITICAL': '\033[4;35m', # Magenta, 4; vuol dire sottolineato
        'D': '\033[3;36m',
        'I': '\033[32m',
        'W': '\033[5;33m',
        'E': '\033[1;31m',
        'C': '\033[4;35m'
    }

    class ColoredFormatter(logging.Formatter):
        def __init__(self, fmt, datefmt):
            super().__init__(fmt, datefmt)

        def format(self, record):
            record.filename = sys.argv[0].split('/')[-1] # In questo modo 'filename' è sempre il nome del __main__
            levelname = record.levelname

            # Se l'output è su un file, evita i colori
            if isinstance(levelname, str) and sys.stdout.isatty():
                log_color = dict_colori.get(levelname, resetta_colore)

                if levelname_completo:
                    record.levelname = f'{log_color}{levelname:<8}{resetta_colore}'
                else:
                    record.levelname = f'{log_color}{levelname[0:1]}{resetta_colore}'
            else:
                if levelname_completo:
                    record.levelname = f'{levelname:<8}'
                else:
                    record.levelname = levelname[0:1]

            if numero_formato == 2 and levelname_completo:
                record.levelname = record.levelname.lower()

            return super().format(record)

    handler = logging.StreamHandler(sys.stdout)

    if numero_formato == 1:
        formato = '%(levelname)s | %(asctime)s.%(msecs)03d | %(filename)s:%(lineno)-4s | %(process)d >>> %(message)s'
    elif numero_formato == 2:
        formato = '%(asctime)s.%(msecs)03d   %(levelname)s   %(filename)s:%(lineno)-4s   %(process)d   %(message)s'

    handler.setFormatter(ColoredFormatter(formato, datefmt='%Y-%m-%d %H:%M:%S'))

    logging.basicConfig(handlers=[handler])
    logger = logging.getLogger()
    level = logging.getLevelName(livello_minimo)
    logger.setLevel(level)

    return logger


config = configparser.ConfigParser()
config.read('./config.ini')
logger = f_logger(config.get('COMMON', 'livello_minimo_logging'))
del (config)

# # # # # # # #   # # # # # # # #   # # # # # # # #   # # # # # # # #   # # # # # # # #
# # # # # # # #   # # # # # # # #   # # # # # # # #   # # # # # # # #   # # # # # # # #
# # # # # # # #   # # # # # # # #   # # # # # # # #   # # # # # # # #   # # # # # # # #

def f_crea_cartella(percorso_cartella):
    """Crea una cartella, printa per conferma e ritorna il percorso passato."""
    os.makedirs(percorso_cartella, exist_ok=True)
    logger.info(f'Creata cartella {percorso_cartella}')

    return percorso_cartella

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_log_ciclo_for(lista_di_liste):
    """Log per un ciclo for."""
    # lista_di_liste. Ogni lista contiene 3 elementi:
    # Il primo è la descrizione, il secondo è l'elemento di ogni ciclo, il terzo è la lista iterata.

    str_output = ''
    for n, i in enumerate(lista_di_liste, 1):
        assert len(i) == 3, 'Ci sono meno di 3 elementi. Modifica.'

        if not type(i[2]) == list:
            i[2] = list(i[2])

        sub_str = f'{i[0]}{i[1]} [{i[2].index(i[1]) + 1}/{len(i[2])}]'
        str_output = str_output + sub_str
        if not n == len(lista_di_liste):
            str_output = str_output + ' · '

    logger.info(str_output)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_printa_tempo_trascorso(t_inizio, t_fine, nota=False):
    """Printa il tempo trascorso."""
    elapsed_tempo = timedelta(seconds=t_fine - t_inizio)

    giorni = f'{elapsed_tempo.days:01}'
    ore = f'{elapsed_tempo.seconds//3600:02}'
    minuti = f'{elapsed_tempo.seconds//60%60:02}'
    secondi = f'{elapsed_tempo.seconds%60:02}'
    millisecondi = elapsed_tempo.microseconds / 1000

    msg = f'{int(secondi)}.{int(millisecondi)} sec'

    if int(minuti) > 0:
        msg = f'{minuti}:{secondi} min'

    if int(ore) > 0:
        msg = f'{ore}:{minuti}:{secondi} ore'

    if int(giorni) > 0:
        if int(giorni) == 1:
            msg = f'{giorni} giorno, {ore}:{minuti}:{secondi} ore'
        else:
            msg = f'{giorni} giorni, {ore}:{minuti}:{secondi} ore'

    if nota:
        msg = f'{nota}: {msg}'

    logger.info(msg)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_copia_script_originali(lista_script, destinazione):
    """Copio gli scipt serviti al processo."""
    for i in lista_script:
        comando = f'cp {i} {destinazione}/.'
        logger.info(comando)
        os.system(comando)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_creazione_df_feature(cartella, nome):
    """Ritorna il dataframe delle feature dei modelli e degli indici associati."""
    df_feature = pd.read_pickle(f'{cartella}/{nome}.pkl').dropna()
    df_indici  = pd.DataFrame(np.arange(0, len(df_feature)), columns=['indici'], index=df_feature.index)

    return df_feature, df_indici

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_perfezionamento_df_feature(df, config):
    """Perfezionamento dei dataframe delle feature."""
    for var_non_usare in ast.literal_eval(config.get('TRAINING-COMMON', 'lista_var_da_non_usare')):
        logger.debug(f'Tolgo {var_non_usare}')
        df = df[df.columns.drop(list(df.filter(regex=var_non_usare)))]

    return df

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_perfezionamento_df_feature_feature_names(s, df, scaler, colonna_variabile_da_prevedere):
    """Perfezionamento dei dataframe delle feature con feature_names_in_ di sklearn."""
    df.columns = [x.replace(f'_{s}', '') for x in df.columns]
    obs = df[colonna_variabile_da_prevedere]
    lista_var_usate_nel_training = list(scaler.feature_names_in_)
    df = df[lista_var_usate_nel_training]
    df = pd.concat([df, obs], axis=1)

    return df

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_creazione_df_osservati(df_feature, config, soglia_pioggia=0.2):
    """Ritorna i dataframe degli osservati per la regressione e la classificazione."""
    df_osservato_reg_orig = df_feature.pop('Precipitazione [mm/3h]')
    df_osservato_cla = df_osservato_reg_orig.apply(lambda x: 0 if (x <= soglia_pioggia) else 1).astype(int)

    return df_osservato_reg_orig, df_osservato_cla

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_train_test_split(df_feature, df_osservato, df_indici, config):
    """Train/Test split."""
    df_X_train, df_X_val, df_y_train, df_y_val, df_indici_train, df_indici_val = train_test_split(df_feature,
                                                                                                  df_osservato,
                                                                                                  df_indici,
                                                                                                  test_size=0.3,
                                                                                                  shuffle=True,
                                                                                                  random_state=int(config.get('COMMON', 'seed')))

    return {
     'df_X_train': df_X_train,
     'df_X_val': df_X_val,
     'df_y_train': df_y_train,
     'df_y_val': df_y_val,
     'df_indici_train': df_indici_train,
     'df_indici_val': df_indici_val
     }


# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_applica_scaler(df_X_train, df_X_val, df_y_train, df_y_val, config, cla_reg=None):
    """Funzione per applicare e ritornare gli scaler."""
    if cla_reg == 'cla':
        (scaler_X := MinMaxScaler(feature_range=(0, 1))) if config.get('TRAINING-CLA', 'tipo_di_scaler') == 'MinMaxScaler' else (scaler_X := StandardScaler())
    elif cla_reg == 'reg':
        (scaler_X := MinMaxScaler(feature_range=(0, 1))) if config.get('TRAINING-REG', 'tipo_di_scaler_target') == 'MinMaxScaler' else (scaler_X := StandardScaler())

    X_train = scaler_X.fit_transform(df_X_train)
    X_val   = scaler_X.transform(df_X_val)

    if cla_reg == 'reg' and config.getboolean('TRAINING-REG', 'scalo_il_target'):
        (scaler_y := MinMaxScaler(feature_range=(0, 1))) if config.get('TRAINING-REG', 'tipo_di_scaler_feature') == 'MinMaxScaler' else (scaler_y := StandardScaler())
        y_train = scaler_y.fit_transform(np.reshape(df_y_train.values, (df_y_train.shape[0], 1))).squeeze()
        y_val   = scaler_y.transform(np.reshape(df_y_val.values, (df_y_val.shape[0], 1))).squeeze()
    else:
        scaler_y = None
        y_train = df_y_train.values
        y_val = df_y_val.values

    return {
        'X_train': X_train,
        'X_val': X_val,
        'y_train': y_train,
        'y_val': y_val,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        }

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_printa_sbilanciamento(df, nome_colonna):
    """Print dello sbilanciamento.

    https://stats.stackexchange.com/questions/239973/a-general-measure-of-data-set-imbalance

    0 -> perfettamente bilanciato
    1 -> totalmente sbilanciato

    """
    conteggio = pd.Series(df.squeeze()).value_counts()
    sbilanciamento = np.round((conteggio.max() - conteggio.min()) / (conteggio.sum() - 2), 3)
    conteggio = (conteggio / len(df)).round(4)

    df_sbil = pd.DataFrame.from_dict({0: conteggio.loc[0], 1: conteggio.loc[1], 'Indice': sbilanciamento}, orient='index')
    df_sbil.columns = [nome_colonna]
    print(f"\n{tabulate(df_sbil, tablefmt='simple', headers='keys')}\n")

    return df_sbil

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_modello_rete(shape, config, cla_reg, trainable, initial_bias=None):
    """Creo il modello di classificazione/regressione."""
    cla_reg = cla_reg.upper()

    nodi_Dense    = ast.literal_eval(config.get(f'TRAINING-{cla_reg}', 'nodi_Dense'))
    coeff_Dense   = ast.literal_eval(config.get(f'TRAINING-{cla_reg}', 'coeff_Dense'))
    coeff_Dropout = ast.literal_eval(config.get(f'TRAINING-{cla_reg}', 'coeff_Dropout'))
    ki            = config.get(f'TRAINING-{cla_reg}', 'kernel_initializer')
    if ki == 'None':
        ki = None
    f_attivazione_output = config.get(f'TRAINING-{cla_reg}', 'f_attivazione_output')
    str_loss      = config.get(f'TRAINING-{cla_reg}', 'loss')
    ottimizzatore = config.get(f'TRAINING-{cla_reg}', 'ottimizzatore')
    lr            = float(config.get(f'TRAINING-{cla_reg}', 'lr'))

    assert len(nodi_Dense) >= 2, f'len(nodi_Dense)={len(nodi_Dense)} ma deve essere almeno 2.'
    assert len(coeff_Dense) >= 2, f'len(coeff_Dense)={len(coeff_Dense)} ma deve essere almeno 2.'
    assert len(coeff_Dropout) >= 2, f'len(coeff_Dropout)={len(coeff_Dropout)} ma deve essere almeno 2.'
    assert len(coeff_Dense) == len(coeff_Dropout), f'len(coeff_Dense)={len(coeff_Dense)} e len(coeff_Dropout)={len(coeff_Dropout)}, ma devono essere uguali.'
    assert coeff_Dense[0] == coeff_Dense[-1], f'coeff_Dense[0]={coeff_Dense[0]} da coeff_Dense[-1]={coeff_Dense[-1]}, ma devono essere uguali.'

    logger.debug('Creo lo scheletro della rete')

    ###########################

    x_in = layers.Input((shape,))

    x = layers.Dropout(coeff_Dropout[0])(x_in)
    x1 = layers.Dense(int(shape * coeff_Dense[0]), activation='relu', kernel_regularizer='l2', kernel_initializer=ki, trainable=trainable)(x)
    # x1 = layers.BatchNormalization()(x1)

    x = layers.Dropout(coeff_Dropout[1])(x1)
    x = layers.Dense(int(shape * coeff_Dense[1]), activation='relu', kernel_initializer=ki, trainable=trainable)(x)

    for c_dense, c_dropout in zip(coeff_Dense[2:-1], coeff_Dropout[2:-1]):
        x = layers.Dropout(c_dropout)(x)
        x = layers.Dense(int(shape * c_dense), activation='relu', kernel_initializer=ki, trainable=trainable)(x)
        # x = layers.BatchNormalization()(x)

    x = layers.Dropout(coeff_Dropout[-1])(x)
    x2 = layers.Dense(int(shape * coeff_Dense[-1]), activation='relu', kernel_initializer=ki, trainable=trainable)(x)
    # x2 = layers.BatchNormalization()(x2)

    xadd = layers.Add()([x1, x2])
    xadd = layers.PReLU(trainable=trainable)(xadd)
    x = layers.Dense(nodi_Dense[0], activation='swish', kernel_regularizer='l2', kernel_initializer=ki)(xadd)

    for n_dense in nodi_Dense[1:]:
        x = layers.Dense(n_dense, activation=layers.LeakyReLU(negative_slope=0.3), kernel_regularizer='l2', kernel_initializer=ki)(x)

    out = layers.Dense(1, activation=f_attivazione_output, bias_initializer=initial_bias, kernel_regularizer='l2')(x)
    modello = models.Model(x_in, out)

    ###########################

    logger.debug('Scelta della loss')

    if str_loss == 'binary_crossentropy':
        loss = losses.BinaryCrossentropy()
    elif str_loss == 'huber':
        loss = losses.Huber(delta=1.0)
    elif str_loss == 'hinge':
        loss = losses.Hinge()
    elif str_loss == 'focal_crossentropy':
        loss = losses.BinaryFocalCrossentropy(apply_class_balancing=False)
    elif str_loss == 'mse':
        loss = losses.MeanSquaredError()
    elif str_loss == 'mae':
        loss = losses.MeanAbsoluteError()
    elif str_loss == 'tss':
        loss = SOL(score='tss', distribution='uniform', mu=0.5, delta=0.1)
    else:
        err = f'Loss {str_loss} non trovata.'
        raise Exception(err)

    logger.debug('Scelta dell\'ottimizzatore')

    if ottimizzatore == 'adam':
        opt = optimizers.Adam(lr)
    elif ottimizzatore == 'RMSprop':
        opt = optimizers.RMSprop(lr)
    elif ottimizzatore == 'sgd':
        opt = optimizers.SGD(lr)
    else:
        err = f'Ottimizzatore {ottimizzatore} non trovato.'
        raise Exception(err)

    logger.debug('Scelta delle metriche da monitorare per il classificatore')

    dict_metriche_compile = {}
    if f_attivazione_output == 'sigmoid':
        dict_metriche_compile['metrics'] = [
            'accuracy',
             # metrics.F1Score(average=None), # Rimane costante, anche se cambio 'average'
             metrics.Precision(name='precision'),
             metrics.Recall(name='recall'),
             metrics.AUC(curve='PR', name='auc')
             ]

    logger.debug('Compilazione del modello')

    modello.compile(loss=loss, optimizer=opt, **dict_metriche_compile)

    return modello

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_param_fit(config, pesi, cla_reg, verbose=2, dict_combo=False):
    """Funzione per il fit."""
    param_fit = {}

    param_fit['verbose'] = verbose
    param_fit['shuffle'] = True
    param_fit['epochs'] = int(config.get(f'TRAINING-{cla_reg.upper()}', 'epoche'))
    param_fit['batch_size'] = int(config.get(f'TRAINING-{cla_reg.upper()}', 'batch_size'))

    if cla_reg == 'cla':
        param_fit[config.get('TRAINING-CLA', 'sample_o_class_weight')] = pesi
    elif cla_reg == 'reg':
        param_fit['sample_weight'] = pesi

    if dict_combo:
        param_fit['batch_size'] = dict_combo['batch_size']

    ### TODO aggiusta questo print
    # print(f"\nparam_fit_{cla_reg}:\n{tabulate(pd.DataFrame.from_dict(param_fit, orient='index'), tablefmt='simple', headers='keys')}\n")

    return param_fit

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_param_early_stopping(config, cla_reg, verbose=2):
    """Funzione per i parametri del early stopping callback."""
    dict_mode = {'val_loss': 'min', 'val_auc': 'max'}
    param_early_stopping = {}

    param_early_stopping['monitor']              = config.get(f'TRAINING-{cla_reg.upper()}', 'early_stopping_monitora')
    param_early_stopping['patience']             = int(config.get(f'TRAINING-{cla_reg.upper()}', 'early_stopping_monitora_patience'))
    param_early_stopping['verbose']              = int(config.get('TRAINING-COMMON', 'verbose'))
    param_early_stopping['start_from_epoch']     = int(config.get(f'TRAINING-{cla_reg.upper()}', 'early_stopping_monitora_start_from_epoch'))
    param_early_stopping['mode']                 = dict_mode[config.get(f'TRAINING-{cla_reg.upper()}', 'early_stopping_monitora')]
    param_early_stopping['baseline']             = None
    param_early_stopping['restore_best_weights'] = True

    print(f"\nparam_early_stopping_{cla_reg}:\n{tabulate(pd.DataFrame.from_dict(param_early_stopping, orient='index'), tablefmt='simple', headers='keys')}\n")

    return param_early_stopping

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_param_reduce_lr(config, cla_reg, verbose=2, dict_combo=False):
    """Funzione per i parametri del reduce learning rate callback."""
    dict_mode = {'val_loss': 'min', 'val_auc': 'max'}
    param_reduce_lr = {}

    param_reduce_lr['monitor']   = config.get(f'TRAINING-{cla_reg.upper()}', 'reduce_lr_monitora')
    param_reduce_lr['factor']    = float(config.get(f'TRAINING-{cla_reg.upper()}', 'reduce_lr_monitora_factor'))
    param_reduce_lr['patience']  = int(config.get(f'TRAINING-{cla_reg.upper()}', 'reduce_lr_monitora_patience'))
    param_reduce_lr['verbose']   = int(config.get('TRAINING-COMMON', 'verbose'))
    param_reduce_lr['mode']      = dict_mode[config.get(f'TRAINING-{cla_reg.upper()}', 'reduce_lr_monitora')]
    param_reduce_lr['min_delta'] = float(config.get(f'TRAINING-{cla_reg.upper()}', 'lr'))
    param_reduce_lr['min_lr']    = float(config.get(f'TRAINING-{cla_reg.upper()}', 'reduce_lr_monitora_min_lr'))

    if dict_combo:
        param_reduce_lr['min_delta'] = dict_combo['learning_rate']

    print(f"\nparam_reduce_lr_{cla_reg}:\n{tabulate(pd.DataFrame.from_dict(param_reduce_lr, orient='index'), tablefmt='simple', headers='keys')}\n")

    return param_reduce_lr

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_param_model_checkpoint(config, cartella_output, cla_reg, verbose=2, dict_combo=False):
    """Funzione per i parametri del model checkpoint callback."""
    param_model_checkpoint = {}

    param_model_checkpoint['filepath']                = f'{cartella_output}/model_checkpoint_{cla_reg}.weights.h5'
    param_model_checkpoint['monitor']                 = 'val_loss'
    param_model_checkpoint['verbose']                 = int(config.get('TRAINING-COMMON', 'verbose'))
    param_model_checkpoint['save_best_only']          = True
    param_model_checkpoint['save_weights_only']       = True
    param_model_checkpoint['mode']                    = 'auto'  # riconosce se la quantità deve essere piccola o grande (come la accuracy)
    param_model_checkpoint['save_freq']               = 'epoch'  # sovrascrive ogni epoca se il modello è migliore
    param_model_checkpoint['initial_value_threshold'] = None

    print(f"\nparam_model_checkpoint_{cla_reg}:\n{tabulate(pd.DataFrame.from_dict(param_model_checkpoint, orient='index'), tablefmt='simple', headers='keys')}\n")

    return param_model_checkpoint

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_controllo_param_vs_sample(modello, X_train):
    """Funzione per printare il numero di parametri e il numero di sample."""
    # print(modello.summary())
    param_trainabili = sum(math.prod(w.shape) for w in modello.trainable_weights)
    # Il numero dei parametri deve essere circa uguale al numero dei sample (len(X_train_cla))
    print(f"\nNumero di parametri trainabili: {param_trainabili:_}")
    print(f"Numero di sample:               {len(X_train):_}")
    rapporto = param_trainabili / len(X_train)
    if rapporto < 1:
        rapporto = 1 / rapporto
    print(f'Rapporto                        {np.round(rapporto, 2)}\n')

    if rapporto > 2:
        logger.warning('Rapporto param vs sample > 2')

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_plot_TF_model(modello, nome_file, dir_out, nome_font='Helvetica', pop_up_plot=False):
    """Salva il modello in png."""
    # !!! Dovevo installare "sudo apt install graphviz"
    # Su Rocky era già installato

    dot = model_to_dot(modello, show_shapes=True, show_dtype=True, show_layer_names=True, show_layer_activations=True, dpi=300)

    # dot.set_graph_defaults(fontname=nome_font)
    # for node in dot.get_nodes():
    #     if node.get_label():
    #         node.set_fontname(nome_font)

    with open(f'{dir_out}/{nome_file}.dot', 'w') as dot_file:
        dot_file.write(dot.to_string())

    os.system(f'dot -Tpng {dir_out}/{nome_file}.dot -o {dir_out}/{nome_file}.png')
    os.system(f'rm {dir_out}/{nome_file}.dot')

    png = plt.imread(f'{dir_out}/{nome_file}.png')
    plt.imshow(png)
    plt.xticks([])
    plt.yticks([])
    if pop_up_plot:
        plt.show()
    plt.close()

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_salvo_plot_training(history, titolo=None, path_salvataggio=None):
    """Salvo il plot del training."""
    df_history = pd.DataFrame(history.history)

    fig, axs = plt.subplots(1, 2)
    df_history[['loss', 'val_loss']].plot(ax=axs[0])
    df_history[[x for x in df_history.columns if x not in ['loss', 'val_loss']]].plot(ax=axs[1])
    axs[0].legend(prop={'size': 6})
    axs[1].legend(prop={'size': 6})
    plt.suptitle(titolo)
    plt.savefig(path_salvataggio, dpi=300, format='png', bbox_inches='tight')
    plt.close()

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_fit_modello(modello, X_train, X_val, y_train, y_val, lista_callbacks, param_fit, cla_reg=None, cartella_output=None, nota=None):
    """Funzione per il fit del modello."""
    y_train = np.float32(y_train)
    y_val = np.float32(y_val)

    history = modello.fit(x=X_train,
                          y=y_train,
                          validation_data=(X_val, y_val),
                          callbacks=lista_callbacks,
                          **param_fit)

    if cartella_output is not None:
        f_salvo_plot_training(history, titolo=f'{cla_reg.capitalize()} - {nota}', path_salvataggio=f'{cartella_output}/history_{cla_reg}.png')
        pd.DataFrame(history.history).to_csv(f'{cartella_output}/history_{cla_reg}.csv')

    return history, modello

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_predict_modello(modello, X):
    """Ritorna il predict del modello sul dataset X."""
    return modello.predict(X, verbose=0).squeeze()

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_cerco_la_soglia_migliore(predict_cla, df_osservato_cla, config, cartella_output=None):
    """Ritorna la soglia migliore per la classificazione post-training."""
    logger.info(f"CERCO LA SOGLIA MIGLIORE CON: {config.get('TRAINING-CLA', 'metrica_soglia_migliore')}")

    soglie_da_valutare = np.round(np.arange(0, 1 + 0.01, 0.01), 2)
    df_score = pd.DataFrame(index=soglie_da_valutare)

    if config.getboolean('TRAINING-CLA', 'cerco_la_soglia_migliore'):

        conteggio_osservato = pd.Series(df_osservato_cla.squeeze()).value_counts()

        auc = average_precision_score(df_osservato_cla.values.squeeze(), predict_cla)

        for soglia in soglie_da_valutare:
            logger.debug(f'soglia {soglia} [{list(soglie_da_valutare).index(soglia) + 1}/{len(soglie_da_valutare)}]')
            predict_cla_soglia = np.where(predict_cla > soglia, 1, 0).squeeze()

            tn, fp, fn, tp = confusion_matrix(df_osservato_cla.values.squeeze(), predict_cla_soglia, labels=[0, 1]).ravel()
            tss = (tp / (fn + tp)) + (tn / (fp + tn)) - 1

            dict_report     = classification_report(df_osservato_cla.values.squeeze(), predict_cla_soglia, zero_division=0, output_dict=True, labels=[0, 1])
            precision_1     = dict_report['1']['precision']
            recall_1        = dict_report['1']['recall']
            f1_score_1      = dict_report['1']['f1-score']
            # precision_0     = dict_report['0']['precision']
            # recall_0        = dict_report['0']['recall']
            # f1_score_0      = dict_report['0']['f1-score']
            accuracy        = dict_report['accuracy']
            diff_prevalenza = abs(pd.Series(predict_cla_soglia).value_counts() - conteggio_osservato).loc[1]

            df_score.loc[soglia, 'f1-score[1]']            = f1_score_1
            df_score.loc[soglia, 'precision[1]']           = precision_1
            df_score.loc[soglia, 'recall[1]']              = recall_1
            df_score.loc[soglia, 'precision[1]+recall[1]'] = precision_1 + recall_1
            df_score.loc[soglia, 'accuracy']               = accuracy
            df_score.loc[soglia, 'tss']                    = tss
            df_score.loc[soglia, 'auc']                    = auc
            df_score.loc[soglia, 'diff_prevalenza']        = diff_prevalenza
            
            if config.get('TRAINING-CLA', 'metrica_soglia_migliore').startswith('f') and config.get('TRAINING-CLA', 'metrica_soglia_migliore').endswith('-score[1]'):
                beta = float(config.get('TRAINING-CLA', 'metrica_soglia_migliore').replace('f', '').replace('-score[1]', ''))
                df_score.loc[soglia, config.get('TRAINING-CLA', 'metrica_soglia_migliore')] = fbeta_score(df_osservato_cla.values.squeeze(), predict_cla_soglia, beta=beta, zero_division=0, labels=[0, 1])

        if config.get('TRAINING-CLA', 'metrica_soglia_migliore') == 'diff_prevalenza':
            soglia_migliore = df_score[config.get('TRAINING-CLA', 'metrica_soglia_migliore')].idxmin(skipna=True)
        else:
            soglia_migliore = df_score[config.get('TRAINING-CLA', 'metrica_soglia_migliore')].idxmax(skipna=True)

        df_score = df_score.round(4)
        df_score.to_csv(f'{cartella_output}/df_score_soglia_migliore.csv', index=True, header=True, mode='w', na_rep=np.nan)
        pd.DataFrame(soglia_migliore, index=[0], columns=['soglia_migliore']).to_csv(f'{cartella_output}/df_soglia_migliore.csv', index=True, header=True, mode='w', na_rep=np.nan)

    else:
        df_score = None
        soglia_migliore = float(config.get('TRAINING-CLA', 'valore_predefinito_soglia'))
        pd.DataFrame(soglia_migliore, index=[0], columns=['soglia_migliore']).to_csv(f'{cartella_output}/df_soglia_migliore.csv', index=True, header=True, mode='w', na_rep=np.nan)

    return df_score, soglia_migliore


# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_printa_report_cla(osservato, predict):
    """Printa il report di classificazione che in origine si chiamava 'df_report_cla_train_val'."""
    df_report = pd.DataFrame.from_dict(classification_report(osservato.values.squeeze(), predict, zero_division=0, output_dict=True, labels=[0, 1])).iloc[:3, :3].round(3)
    accuracy = df_report['accuracy'].values[0]
    df_report = df_report[['0', '1']]
    print('\nTraining+Validation:\n')
    print(f'Accuracy = {accuracy}\n')
    print(tabulate(df_report, tablefmt='simple', headers='keys'))
    print()

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_prendo_istanti_per_regressore(config, obs_cla, obs_reg, predict_soglia_train_val_cla, feature, indici):
    """Prendo gli istanti su cui allenerò il regressore."""
    cosa_uso = config.get('TRAINING-REG', 'cosa_uso_per_il_regressore')

    if cosa_uso == 'uso_tutto':
        istanti_per_regressore = indici

    elif cosa_uso == 'uso_i_TP':
        df_tmp = pd.concat([obs_cla, predict_soglia_train_val_cla, indici], axis=1)
        istanti_per_regressore = df_tmp[(df_tmp['Precipitazione [mm/3h]'] == 1.0) & (df_tmp['predict_cla_con_soglia_migliore'] == 1.0)]

    elif cosa_uso == 'uso_i_P':
        df_tmp = pd.concat([predict_soglia_train_val_cla, indici], axis=1)
        istanti_per_regressore = df_tmp[df_tmp['predict_cla_con_soglia_migliore'] == 1.0]

    elif cosa_uso  == 'uso_istanti_pioggia_osservata':
        df_tmp = pd.concat([obs_cla, indici], axis=1)
        istanti_per_regressore = df_tmp[df_tmp['Precipitazione [mm/3h]'] == 1.0]

    elif cosa_uso == 'TP_50+Random_TN_50':
        df_tmp = pd.concat([obs_cla, predict_soglia_train_val_cla, indici], axis=1)

        df_istanti_TP = df_tmp[(df_tmp['Precipitazione [mm/3h]'] == 1.0) & (df_tmp['predict_cla_con_soglia_migliore'] == 1.0)]
        df_istanti_TN = df_tmp[(df_tmp['Precipitazione [mm/3h]'] == 0.0) & (df_tmp['predict_cla_con_soglia_migliore'] == 0.0)]
        df_istanti_TN = df_istanti_TN.sample(n=int(df_istanti_TP.shape[0]), replace=False, random_state=int(config.get('COMMON', 'seed')))
        istanti_per_regressore = pd.concat([df_istanti_TN, df_istanti_TP], axis=0)

    ### TODO Generalizza
    # elif cosa_uso.startswith('percentili') and cosa_uso.endswith('ECMWF'):
    #     pioggia_ECMWF = feature['pioggia_A_ECMWF']

    #     df_tmp = pd.concat([pioggia_ECMWF, indici], axis=1)
    #     range_percentili = cosa_uso.split('_')[1].split('-')

    #     percentili = np.percentile(pioggia_ECMWF[pioggia_ECMWF >= 0.2].values, np.arange(0, 101, 1), method='averaged_inverted_cdf')
    #     p0 = percentili[int(range_percentili[0])]
    #     p1 = percentili[int(range_percentili[1])]

    #     print(f'\nPercentile {int(range_percentili[0])} di ECMWF: {np.round(p0, 3)}')
    #     print(f'Percentile {int(range_percentili[1])} di ECMWF: {np.round(p1, 3)}\n')

    #     istanti_per_regressore = df_tmp[(df_tmp['pioggia_A_ECMWF'] >= p0) & (df_tmp['pioggia_A_ECMWF'] < p1)]

    logger.info(f'Per la regressione rimane il {np.round(istanti_per_regressore.shape[0] / obs_cla.shape[0] * 100, 1)}% dei dati usati per la classificazione.')

    return istanti_per_regressore


# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_confronta_liste_di_array(lista_A, lista_B, atol=1e-8):
    """Confronto due liste di array per vedere se sono uguali o no."""
    if len(lista_A) != len(lista_B):
        return False

    for array_A, array_B in zip(lista_A, lista_B):
        if not np.allclose(array_A, array_B, atol=atol):
            return False

    return True

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_errori_regressione(osservato, previsto, nome_df=None):
    """Funzione per gli errori di regressione."""
    df = pd.DataFrame(columns=[nome_df])

    previsto = np.array(previsto).squeeze()
    osservato = np.array(osservato).squeeze()

    try:
        dimensione_dei_dati = len(osservato)
    except TypeError:
        dimensione_dei_dati = 1 # Ha dimensione 1

    errore = previsto - osservato

    try:
        df.loc['bias'] = (1 / dimensione_dei_dati) * np.sum(errore)
    except ZeroDivisionError:
        df.loc['bias'] = np.nan

    try:
        df.loc['mae'] = (1 / dimensione_dei_dati) * np.sum(abs(errore))
    except ZeroDivisionError:
        df.loc['mae'] = np.nan

    df.loc['nbias']   = 100 * (np.sum(errore) / np.sum(osservato))
    df.loc['nmae']    = 100 * (np.sum(abs(errore)) / np.sum(abs(osservato)))
    df.loc['rmse']    = np.sqrt(np.sum(errore ** 2) / dimensione_dei_dati)
    df.loc['nrmse']   = 100 * (np.sqrt(np.sum(errore ** 2) / np.sum(osservato ** 2)))

    if previsto.size == 0 or previsto.size == 1:
        # Se è 0 vuol dire che, ad esempio, non ci sono TP
        df.loc['pearson'] = 0
    else:
        df.loc['pearson'] = np.sum((previsto - np.mean(previsto)) * (osservato - np.mean(osservato))) / np.sqrt(np.sum((previsto - np.mean(previsto)) ** 2) * np.sum((osservato - np.mean(osservato)) ** 2))

    if np.isnan(df.loc['pearson'].iloc[0]):
        # raise Exception('In questo caso non so cosa fare... una delle due serie dovrebbe essere costante.')
        # Oppure o l'osservato o la previsione sono costanti.
        # Metto 0 per proseguire.
        df.loc['pearson'] = 0

    return df

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_printa_errori_reg(osservato, predict, nome_df):
    """Printa gli errori di regressione che in origine si chiamava 'df_errori_train_val_reg'."""
    df_errori = f_errori_regressione(osservato, predict, nome_df=nome_df)
    print(f"\n{tabulate(df_errori, tablefmt='simple', headers='keys')}\n")

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_predict_stazione(cartella_dati,
                       cartella_modello_trainato,
                       s,
                       k,
                       df_feature_stazione,
                       df_indici_stazione,
                       config,
                       modello_cla,
                       modello_reg,
                       scaler_cla,
                       scaler_reg):
    """Funzione per fare il predict completo di una stazione di test."""
    df_feature_stazione.columns = [x.replace(f'_{s}', '') for x in df_feature_stazione.columns]

    logger.debug('ESTRAGGO GLI OSSERVATI ELIMINANDOLI DAL DATAFRAME DELLE FEATURE')
    df_osservato_reg, df_osservato_cla = f_creazione_df_osservati(df_feature_stazione, config, soglia_pioggia=0.2)
    assert df_osservato_reg.max() != 0 and df_osservato_cla.max() == 1

    logger.debug('ORDINO LE PREVISIONI IN DEI DATAFRAME')
    df_previsioni = pd.DataFrame(np.nan, index=df_feature_stazione.index, columns=[f'{s}_cla_prob', f'{s}_cla_soglia', f'{s}_reg', f'{s}_cla+soglia_reg', f'{s}_obs_reg', f'{s}_obs_cla'])

    # === cla_prob
    X_stazione_cla = scaler_cla.transform(df_feature_stazione)
    previsone_cla_prob = modello_cla.predict(X_stazione_cla, verbose=0).squeeze()
    
    # === Nel caso avessi usato le ricalibrazioni
    if config.getboolean('TRAINING-CLA', 'pesi') and config.get('TRAINING-CLA', 'sample_o_class_weight') == 'class_weight' and config.get('TRAINING-CLA', 'metodo_pesi') == 'Caplin_arXiv_2022':
        beta1 = float(pd.read_csv(f'{cartella_modello_trainato}/fold_{k}/df_beta_1.csv', index_col=0).iloc[0, 0])
        previsone_cla_prob = f_ricalibrazione_Caplin(beta1, previsone_cla_prob)

    if config.getboolean('TRAINING-CLA', 'pesi') and config.get('TRAINING-CLA', 'sample_o_class_weight') == 'class_weight' and config.get('TRAINING-CLA', 'metodo_pesi') == 'temperature_scaling':
        T_opt = float(pd.read_csv(f'{cartella_modello_trainato}/fold_{k}/df_T_opt.csv', index_col=0).iloc[0, 0])
        previsone_cla_prob = temperature_scaling(previsone_cla_prob, T_opt)

    # === cla_soglia
    soglia_migliore = pd.read_csv(f'{cartella_dati}/df_soglia_migliore.csv', index_col=0).iloc[0, 0]
    previsone_cla_soglia = np.where(previsone_cla_prob >= soglia_migliore, 1, 0).squeeze()

    # === reg
    X_stazione_reg = scaler_reg.transform(df_feature_stazione)
    previsone_reg = modello_reg.predict(X_stazione_reg, verbose=0).squeeze()
    previsone_reg = np.where(previsone_cla_soglia == 1, previsone_reg, 0)

    if config.getboolean('TRAINING-REG', 'scalo_il_target'):
        scaler_y_reg = pickle.load(open(f'{cartella_modello_trainato}/fold_{k}/scaler_y_reg.pkl', 'rb'))
        previsone_reg = scaler_y_reg.inverse_transform(np.reshape(previsone_reg, (previsone_reg.shape[0], 1))).squeeze()

    # === cla+soglia_reg
    df_previsione_cla_soglia_reg = pd.DataFrame(np.where(previsone_cla_soglia == 0, 0, previsone_reg), columns=[f'{s}_cla+soglia_reg'], index=df_feature_stazione.index)

    logger.debug('UNISCO LE PREVISIONI IN UN UNICO DATAFRAME')
    df_previsioni[f'{s}_cla_prob']       = pd.DataFrame(previsone_cla_prob, index=df_feature_stazione.index)
    df_previsioni[f'{s}_cla_soglia']     = pd.DataFrame(previsone_cla_soglia, index=df_feature_stazione.index)
    df_previsioni[f'{s}_reg']            = pd.DataFrame(previsone_reg, index=df_feature_stazione.index)
    df_previsioni[f'{s}_cla+soglia_reg'] = df_previsione_cla_soglia_reg
    df_previsioni[f'{s}_obs_reg']        = df_osservato_reg
    df_previsioni[f'{s}_obs_cla']        = df_osservato_cla

    df_previsioni = df_previsioni.astype(float)
    df_previsioni = df_previsioni.reindex(pd.date_range('2020-01-01', '2025-01-01', freq='3h'))

    return df_previsioni

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_errori_classificazione(osservato, previsto, nome_df=None):
    """Funzione per gli errori di classificazione."""
    df = pd.DataFrame(columns=[nome_df])

    previsto = np.array(previsto).squeeze()
    osservato = np.array(osservato).squeeze()

    df_report = pd.DataFrame.from_dict(classification_report(osservato, previsto, zero_division=0, output_dict=True, labels=[0, 1]), orient='columns').rename(columns={'0.0': '0', '1.0': '1'})

    tn, fp, fn, tp = confusion_matrix(osservato, previsto, labels=[0, 1]).ravel()

    df.loc['tn'] = tn
    df.loc['fp'] = fp
    df.loc['fn'] = fn
    df.loc['tp'] = tp

    df.loc['num_positive'] = tp + fn
    df.loc['num_negative'] = fp + tn
    df.loc['num_pred_pos'] = tp + fp
    df.loc['num_pred_neg'] = fn + tn

    df.loc['tss'] = (tp / (fn + tp)) + (tn / (fp + tn)) - 1
    df.loc['hss'] = 2 * (tp * tn - fp * fn) / (df.loc['num_positive'].iloc[0] * df.loc['num_pred_neg'].iloc[0] + df.loc['num_pred_pos'].iloc[0] * df.loc['num_negative'].iloc[0])
    df.loc['csi'] = tp / (tp + fp + fn)

    df.loc['tnr'] = tn / df.loc['num_negative'].iloc[0]
    df.loc['fpr'] = fp / df.loc['num_negative'].iloc[0]
    df.loc['fnr'] = fn / df.loc['num_positive'].iloc[0]
    df.loc['tpr'] = tp / df.loc['num_positive'].iloc[0]

    df.loc['tot_population'] = df.loc['num_positive'].iloc[0] + df.loc['num_negative'].iloc[0]
    df.loc['accuracy'] = df_report['accuracy'].iloc[0] * 100
    df.loc['balanced_accuracy'] = (df.loc['tpr'].iloc[0] + df.loc['tnr'].iloc[0] / 2) * 100

    df.loc['prevalence[1]'] = df.loc['num_positive'].iloc[0] / df.loc['tot_population'].iloc[0]
    df.loc['prevalence[0]'] = df.loc['num_negative'].iloc[0] / df.loc['tot_population'].iloc[0]
    # df.loc['prevalence[1]'] = Counter(osservato)[1] / df.loc['tot_population'].iloc[0]
    # df.loc['prevalence[0]'] = Counter(osservato)[0] / df.loc['tot_population'].iloc[0]

    df.loc['precision[0]'] = df_report.loc['precision', '0']
    df.loc['recall[0]'] = df_report.loc['recall', '0']
    df.loc['f1-score[0]'] = df_report.loc['f1-score', '0']
    df.loc['precision[1]'] = df_report.loc['precision', '1']
    df.loc['recall[1]'] = df_report.loc['recall', '1']
    df.loc['f1-score[1]'] = df_report.loc['f1-score', '1']

    # df.loc['npv'] = tn / df.loc['num_pred_neg'].iloc[0]
    # df.loc['fdr'] = fp / df.loc['num_pred_pos'].iloc[0]
    # df.loc['for'] = fn / df.loc['num_pred_neg'].iloc[0]
    # df.loc['ppv'] = tp / df.loc['num_pred_pos'].iloc[0]

    # df.loc['markedness'] = df.loc['ppv'][0] + df.loc['npv'][0] - 1
    # df.loc['fowlkes_mallows'] = np.sqrt(df.loc['ppv'][0] * df.loc['tpr'][0])
    # df.loc['matthews_corr'] = np.sqrt(df.loc['tpr'][0] * df.loc['tnr'][0] * df.loc['ppv'][0] * df.loc['npv'][0]) - np.sqrt(df.loc['fnr'][0] * df.loc['fpr'][0] * df.loc['for'][0] * df.loc['fdr'][0])

    # df.loc['informedness'] = df.loc['tpr'][0] + df.loc['tnr'][0] - 1
    # df.loc['prevalence_threshold'] = (np.sqrt(df.loc['tpr'][0] * df.loc['fpr'][0]) - df.loc['tpr'][0]) / (df.loc['tpr'][0] - df.loc['fpr'][0])
    # df.loc['lr+'] = df.loc['tpr'][0] / df.loc['fpr'][0]
    # df.loc['lr-'] = df.loc['fnr'][0] / df.loc['tnr'][0]
    # df.loc['dor'] = df.loc['lr+'][0] / df.loc['lr-'][0]

    return df

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_skill_score(indice_previsto, indice_benchmark, indice_ottimale, mirror=False):
    """Funzione per il calcolo degli Skill Score."""
    try:
        indice_previsto  = float(indice_previsto[0])
        indice_benchmark = float(indice_benchmark[0])
    except IndexError:
        indice_previsto  = float(indice_previsto)
        indice_benchmark = float(indice_benchmark)

    assert type(indice_previsto) == float, '\'indice_previsto\' non è un float'
    assert type(indice_benchmark) == float, '\'indice_benchmark\' non è un float'

    try:
        ss = (indice_previsto - indice_benchmark) / (indice_ottimale - indice_benchmark)
    except ZeroDivisionError:
        ss = 0

    if not mirror:
        return ss * 100

    else:
        if ss > 0:
            return ss * 100

        else:
            ss = -(indice_benchmark - indice_previsto) / (indice_ottimale - indice_previsto)
            return ss * 100

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_dataframe_ds_variabili(lista_ds):
    """Ritorna il dataframe che lega dataset alle variabili.

    Parameters
    ----------
    lista_ds : list
        Lista che contiene i vari dataset.

    Returns
    -------
    df_attributi : pandas.core.frame.DataFrame
        Il dataframe che contiene gli attributi, oltre
        all'indice del dataset che contiene quella variabile.

    """
    df_attrs = pd.DataFrame()

    for i, ds in enumerate(lista_ds):
        for v in [x for x in ds.data_vars]:
            df_attrs = pd.concat([df_attrs, pd.DataFrame({**{'id_ds': i}, **ds[v].attrs}, index=[v])])

    ### Elimino le colonne i cui valori sono comuni a tutte le righe
    for i in df_attrs:
        if len(set(df_attrs[i].tolist())) == 1:
            df_attrs = df_attrs.drop(columns=[i])

    df_attrs = df_attrs.drop(columns=['long_name']) # doppione di 'GRIB_name'
    df_attrs = df_attrs.drop(columns=['standard_name']) # doppione di 'GRIB_cfName'
    df_attrs = df_attrs.drop(columns=['GRIB_cfName']) # non ha importanza, sono quasi tutti 'unknown'
    df_attrs = df_attrs.drop(columns=['units']) # doppione di 'GRIB_units'
    df_attrs = df_attrs.drop(columns=['GRIB_shortName', 'GRIB_cfVarName']) # doppioni dell'index

    if 'GRIB_dataType' not in df_attrs:
        df_attrs['GRIB_dataType'] = 'fc' # Nei grib più recenti 'an' e 'fc' sono uniti

    return df_attrs

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_round(a, digits=3):
    """Arrotonda i float.

    Parameters
    ----------
    a : float
        Un numero.
    digits : int, optional
        Quante cifre dopo la virgola mantenere. The default is 3.

    Returns
    -------
    np.float32

    """
    if str(a).split('.')[0] == '0':
        return np.float32(a)

    else:
        return np.float32(np.round(a, decimals=digits))

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #


def SOL(score = 'accuracy', distribution = 'uniform', mu = 0.5, delta = 0.1, mode = 'average'):
    """Score-Oriented Loss (SOL).

    Compute the expected confusion matrix defined by the following elements
           n
      TP = ∑  y_i * F(p_i)
           n
      TN = ∑  (1 - y_i) * (1 - F(p_i))
          i=1
           n
      FP = ∑  (1 - y_i) * F(p_i)
          i=1
           n
      FN = ∑  y_i * (1 - F(p_i))
          i=1

      where y_i represents the true label, p_i represents the predicted probability given by p_i = sigmoid(x_i) and
      F represents the a priori distribution for the threshold.

      The Score-Oriented loss is defined on the elements of the expected confusion matrix as follows

      loss = - score(TP,TN,FP,FN) + 1,

      where score represents the chosen skill score.

      Example
      if score = 'accuracy'
      then
      loss = - (TP + TN) / (TP + FN + TN + FP) + 1

    Authors: Guastavino S. & Marchetti F.

    References: https://arxiv.org/abs/2103.15522

    Usage:
     model.compile(loss=SOL(score = 'accuracy', distribution = 'uniform', mu = 0.5, delta = 0.1, mode = 'average'))

    Parameters
    ----------
    score : string, the chosen score used to build the loss. Implemented
            choices are ['accuracy','precision','recall','specificity',
            'f1_score','tss','csi','hss1','hss2'].

    distribution : string, the a priori distribution for the threshold.
                   Implemented choices are ['uniform','cosine'].

    mu : scalar in (0,1) or list of scalars in (0,1). If the chosen
         distribution is 'cosine', mu is the mean of the raised cosine
         distribution. In the multiclass case, mu can be defined as a list of
         values, one for each one-vs-rest classification, so that
         len(mu) = number of classes.
         If the the chosen distribution is 'uniform', this parameter is
         ignored.

    delta : scalar in (0,1). If the chosen distribution is 'cosine', then
            [mu-delta,mu+delta] is the support of the raised cosine
            distribution. In the multiclass case, delta can be defined as a
            list values, one for each one-vs-rest classification, so that
            len(delta) = number of classes.
            If the the chosen distribution is 'uniform', this parameter is
            ignored.

    mode : string in ['average','weighted']. In the multiclass case, it
           determines in which way the contributes of the one-vs-rest tasks
           are combined in a unique score.
           If the problem is not multiclass, this parameter is ignored.
    """
    """Da una mail:
    Caro Andrea,

    ti mando il link al codice github in cui c'è il codice delle score-oriented loss function

    https://urlsand.esvalabs.com/?u=https%3A%2F%2Fgithub.com%2Fcesc14%2FSOL%2Fblob%2Fmain%2Fsol.py&e=ed7a584b&h=f3aa42c4&f=y&p=y
    Un esempio su come utilizzare la loss per allenare una rete model

    -----------------------------------------------------------------

    from sol import SOL

    loss_sol = SOL(score='tss',distribution='uniform', mu=0.5, delta=0.1)

    model.compile(loss=loss_sol, optimizer=optimizer, metrics=metrics, run_eagerly=True)

    --------------------------------------------------------------------

    Per qualsiasi domanda sono disponibile (anche per l'uso).

    Inoltre riporto il link al paper in cui sono spiegate

    https://urlsand.esvalabs.com/?u=https%3A%2F%2Fdoi.org%2F10.1016%2Fj.patcog.2022.108913&e=ed7a584b&h=be171d05&f=y&p=y
    Sabrina
    """

    pi = tf.constant(math.pi)

    acc = lambda TN,FP,FN,TP: tf.math.divide_no_nan(TP+TN,TN+FP+FN+TP)
    prec = lambda TN,FP,FN,TP: tf.math.divide_no_nan(TP,FP+TP)
    rec = lambda TN,FP,FN,TP: tf.math.divide_no_nan(TP,FN+TP)
    spec = lambda TN,FP,FN,TP: tf.math.divide_no_nan(TN,FP+TN)
    f1s = lambda TN,FP,FN,TP: 2.*tf.math.divide_no_nan(prec(TN,FP,FN,TP)*rec(TN,FP,FN,TP),prec(TN,FP,FN,TP)+rec(TN,FP,FN,TP))
    tss = lambda TN,FP,FN,TP: rec(TN,FP,FN,TP)+spec(TN,FP,FN,TP)-1.
    csi = lambda TN,FP,FN,TP: tf.math.divide_no_nan(TP,FN+FP+TP)
    hss1 = lambda TN,FP,FN,TP: tf.math.divide_no_nan(TP-FP,FN+TP)
    hss2 = lambda TN,FP,FN,TP: tf.math.divide_no_nan(2.*((TP*TN)-(FP*FN)),((TP+FN)*(FN+TN))+((TP+FP)*(TN+FP)))

    F_unif = lambda x: x
    F_cos = lambda x,mu,delta: tf.where(x<mu-delta,0.,tf.where(x>mu+delta,1.,0.5*(1.+tf.math.divide(x-mu,delta)+1./pi*tf.math.sin(pi*tf.math.divide(x-mu,delta)))))

    ###############################################################################################################################

    if score == 'accuracy':
        score = acc
    if score == 'precision':
        score = prec
    if score == 'recall':
        score = rec
    if score == 'specificity':
        score = spec
    if score == 'f1_score':
        score = f1s
    if score == 'tss':
        score = tss
    if score == 'csi':
        score = csi
    if score == 'hss1':
        score = hss1
    if score == 'hss2':
        score = hss2

    if distribution == 'uniform':
        distr = F_unif

    if distribution == 'cosine':
        if type(mu) is not list:
            distr = lambda x: F_cos(x,mu,delta)
        else:
            distr = [lambda x: F_cos(x,mu[j],delta[j]) for j in range(0,len(mu))]

    def SOL_(y_true, y_pred):

        y_true = tf.convert_to_tensor(y_true, tf.float32)
        y_pred = tf.convert_to_tensor(y_pred, tf.float32)

        if y_pred.shape[1] == 1:

            TN = tf.reduce_sum((1.-y_true)*(1.-distr(y_pred)))
            TP = tf.reduce_sum(y_true*distr(y_pred))
            FP = tf.reduce_sum((1.-y_true)*distr(y_pred))
            FN = tf.reduce_sum(y_true*(1.-distr(y_pred)))

            return -score(TN,FP,FN,TP) + 1.

        else:

            score_arr = []
            num_c0_arr = []


            for j in range(0,y_pred.shape[1]):

                y_pred_ = y_pred[:,j]
                y_true_ = y_true[:,j]

                if type(mu) is not list:

                    TN = tf.reduce_sum((1.-y_true_)*(1.-distr(y_pred_)))
                    TP = tf.reduce_sum(y_true_*distr(y_pred_))
                    FP = tf.reduce_sum((1.-y_true_)*distr(y_pred_))
                    FN = tf.reduce_sum(y_true_*(1.-distr(y_pred_)))

                else:

                    TN = tf.reduce_sum((1.-y_true_)*(1.-distr[j](y_pred_)))
                    TP = tf.reduce_sum(y_true_*distr[j](y_pred_))
                    FP = tf.reduce_sum((1.-y_true_)*distr[j](y_pred_))
                    FN = tf.reduce_sum(y_true_*(1.-distr[j](y_pred_)))

                score_arr.append(score(TN,FP,FN,TP))

                if mode == 'weighted':
                    num_c0_arr.append(tf.cast(tf.shape(y_true_)[0], tf.float32)-tf.reduce_sum(y_true_))

            score_arr = tf.stack(score_arr,axis=0)

            if mode == 'weighted':
                num_c0_arr = tf.stack(num_c0_arr,axis=0)
                final_score = tf.math.divide_no_nan(tf.reduce_sum (score_arr*num_c0_arr),tf.reduce_sum(num_c0_arr))

            if mode == 'average':
                final_score = tf.math.reduce_mean(score_arr)

            return -final_score + 1.

    return SOL_

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_assegna_pesi_training(config, df_y_train_reg, df_osservato_reg_orig, df_indici_train_cla, y_train_cla, df_sbil_train_cla, df_y_train_cla, cla_reg=None):
    """Ritorna i pesi per il modello."""
    ### Per altri dettagli: https://www.tensorflow.org/versions/r2.0/api_docs/python/tf/keras/Model#fit

    print(f"\nPesi {cla_reg} = {config.getboolean(f'TRAINING-{cla_reg.upper()}', 'pesi')}")
    print(f"metodo_pesi = {config.get(f'TRAINING-{cla_reg.upper()}', 'metodo_pesi')}\n")

    beta1 = None
    norm_pesi = MinMaxScaler(feature_range=(0.2, 0.8))

    if cla_reg == 'cla':
        valori_precipitazione_reg_tradotti_in_cla = df_osservato_reg_orig.iloc[df_indici_train_cla.values.squeeze()]

        if config.get('TRAINING-CLA', 'sample_o_class_weight') == 'sample_weight':

            if config.get('TRAINING-CLA', 'metodo_pesi') == 'peso_maggiore_alle_piogge_deboli':
                ### Test pensato da Andrea per vedere se il problema delle precipitazioni deboli è risolvibile
                pesi = norm_pesi.fit_transform((np.where(valori_precipitazione_reg_tradotti_in_cla == 0, 1, 0.2 / valori_precipitazione_reg_tradotti_in_cla)).reshape(-1, 1)).squeeze().round(5)

            elif config.get('TRAINING-CLA', 'metodo_pesi') == 'peso_maggiore_alle_piogge_forti':
                pesi = norm_pesi.fit_transform((valori_precipitazione_reg_tradotti_in_cla ** float(config.get('TRAINING-CLA', 'esp_pesi_cumulata'))).values.reshape(-1, 1)).squeeze().round(5)

            elif config.get('TRAINING-CLA', 'metodo_pesi') == 'denseweight':
                # https://github.com/SteiMi/denseweight
                # https://datascience.stackexchange.com/questions/41208/how-to-weight-loss-in-regression
                dw = DenseWeight(alpha=float(config.get('TRAINING-CLA', 'esp_pesi_cumulata'))) # più è grande alpha, più peso si da ai valori alti. Se <1 è come se fosse ==1.
                pesi = dw.fit(valori_precipitazione_reg_tradotti_in_cla.values)
                pesi = norm_pesi.fit_transform((pesi).reshape(-1, 1)).squeeze().round(5)

            else:
                raise Exception("Nessuna condizione soddifatta con il sample_weight.")

        elif config.get('TRAINING-CLA', 'sample_o_class_weight') == 'class_weight':

            if config.get('TRAINING-CLA', 'metodo_pesi') == 'sklearn':
                # Metodo comune usanto anche nei tutorial TF
                array_pesi = compute_class_weight(class_weight='balanced', classes=np.array([0, 1]), y=y_train_cla)
                pesi = {0: array_pesi[0], 1: array_pesi[1]}

            elif config.get('TRAINING-CLA', 'metodo_pesi') == 'prevalenza':
                # Metodo basato sulle prevalenze
                pesi = {0: df_sbil_train_cla.loc[1, 'y_train_cla'], 1: df_sbil_train_cla.loc[0, 'y_train_cla']}

            elif config.get('TRAINING-CLA', 'metodo_pesi') == 'Caplin_arXiv_2022':
                # https://urlsand.esvalabs.com/?u=https%3A%2F%2Farxiv.org%2Fpdf%2F2205.04613&e=cbfae827&h=2e08ba0c&f=y&p=y
                # I pesi sono praticamente identici a quelli con il metodo 'prevalenza'. beta1 deve essere in [0, 1]
                assert config.get('TRAINING-CLA', 'loss') == 'binary_crossentropy', 'I pesi beta1 si possono usare soltanto se la loss è la binary_crossentropy.'
                beta1 = len(df_y_train_cla[df_y_train_cla == 0]) / len(df_y_train_cla)
                pesi = {0: round(1 - beta1, 4), 1: round(beta1, 4)}
                
                print(f'beta1 = {beta1}')
                
            elif config.get('TRAINING-CLA', 'metodo_pesi') == 'temperature_scaling':
                # https://chatgpt.com/c/67d92526-43b8-8005-991a-869f85ffbe79 --> risposta in fondo
                pesi = {0: df_sbil_train_cla.loc[1, 'y_train_cla'], 1: df_sbil_train_cla.loc[0, 'y_train_cla']}
                
            else:
                raise Exception("Nessuna condizione soddifatta con il class_weight.")

    else:

        if config.get('TRAINING-REG', 'metodo_pesi') == 'peso_maggiore_alle_piogge_deboli':
            # In realtà df_y_train == 0 non può succedere se prendo i TP o tutti gli istanti di pioggia, ma può succedere negli altri casi.
            pesi = norm_pesi.fit_transform((np.where(df_y_train_reg == 0, 1, 0.2 / df_y_train_reg)).reshape(-1, 1)).squeeze().round(5)

        elif config.get('TRAINING-REG', 'metodo_pesi') == 'peso_maggiore_alle_piogge_forti':
            pesi = norm_pesi.fit_transform((df_y_train_reg ** float(config.get('TRAINING-REG', 'esp_pesi_cumulata'))).values.reshape(-1, 1)).squeeze().round(5)

        elif config.get('TRAINING-REG', 'metodo_pesi') == 'denseweight':
            dw = DenseWeight(alpha=float(config.get('TRAINING-CLA', 'esp_pesi_cumulata'))) # più è grande alpha, più peso si da ai valori alti. Se <1 è come se fosse ==1.
            pesi = dw.fit(df_y_train_reg.values.squeeze())
            pesi = norm_pesi.fit_transform((pesi).reshape(-1, 1)).squeeze().round(5)

        else:
            raise Exception("Nessuna condizione soddifatta per i pesi sul regressore.")

    return beta1, pesi

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_ricalibrazione_Caplin(beta_1, previsione_scalibrata, cartella_output=False):
    """Funzione per la ricalibrazione usando i pesi Caplin."""
    if cartella_output:
        pd.DataFrame(beta_1, index=[0], columns=['beta_1']).to_csv(f'{cartella_output}/df_beta_1.csv', index=True, header=True, mode='w', na_rep=np.nan)

    return (1 - beta_1) * previsione_scalibrata / (beta_1 + (1 - 2 * beta_1) * previsione_scalibrata)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def plotta_learning_rate_customizzato(cla_reg, cartella_output, quale_funzione='lineare', lr_iniziale=1e-2, lr_min=1e-5, max_num_epoche=150, n_epoche_al_minimo=50):
    """Serve a f_learning_rate_customizzato."""
    x = np.arange(1, max_num_epoche)

    if quale_funzione == 'lineare':
        lr = lr_iniziale + (lr_min - lr_iniziale) / (max_num_epoche - n_epoche_al_minimo) * x
        lr = np.clip(lr, a_min=lr_min, a_max=lr_iniziale)

    elif quale_funzione == 'esponenziale':
        lr = lr_iniziale * ((lr_min / lr_iniziale) ** (1 / (max_num_epoche - n_epoche_al_minimo))) ** x
        lr = np.clip(lr, a_min=lr_min, a_max=lr_iniziale)

    elif quale_funzione == 'esponenziale_sinusoidale':
        alpha = 0.05
        beta = 0.2
        T = 4
        b = 0.1
        esp = math.e
        fattore_per_corr_il_massimo = 0.36
        # per anticipare il minimo diminuisci T o aumenta alpha

        lr = lr_iniziale * fattore_per_corr_il_massimo * esp ** (-alpha * x / T) * (np.sin(beta * (x / (b * 2 * math.pi))) + esp ** (-alpha * x / T) + 1)
        lr = np.clip(lr, a_min=lr_min, a_max=lr_iniziale)

    plt.plot(x, lr)
    plt.ticklabel_format(axis='y', style='scientific')
    plt.axhline(y=lr_iniziale, color='r', linestyle='--', zorder=-2)
    plt.axhline(y=lr_min, color='r', linestyle='--', zorder=-2)
    plt.xlabel('Epochs')
    plt.ylabel('Learning Rate')
    plt.savefig(f'{cartella_output}/funzione_learning_rate_{cla_reg}.png', dpi=300, format='png', bbox_inches='tight')
    plt.close()

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_learning_rate_customizzato(config, cartella_output, cla_reg=None):
    """Funzione per il learning rate variabile."""
    diz = {}

    diz['tipo_di_decrescita'] = config.get(f'TRAINING-{cla_reg.upper()}', 'tipo_di_decrescita')
    diz['lr_iniziale']        = float(config.get(f'TRAINING-{cla_reg.upper()}', 'lr_iniziale'))
    diz['lr_minimo']          = float(config.get(f'TRAINING-{cla_reg.upper()}', 'lr_minimo'))
    diz['max_epoche']         = int(config.get(f'TRAINING-{cla_reg.upper()}', 'max_epoche'))
    diz['n_epoche_al_minimo'] = int(diz['max_epoche'] * 0.3)

    print(f"\nparam_learning_rate_customizzato_{cla_reg}:\n{tabulate(pd.DataFrame.from_dict(diz, orient='index'), tablefmt='simple', headers='keys')}\n")

    def f_decrescita_esp_LR(epoch):
        # https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/LearningRateScheduler
        # https://www.semanticscholar.org/paper/Exponential-decay-sine-wave-learning-rate-for-fast-An-Wang/7c8c94ee1041fc0e49901ab7671239f7c5c1b6be
        # https://math.stackexchange.com/questions/2885002/function-for-sine-wave-between-two-exponential-cuves
        # https://towardsdatascience.com/learning-rate-schedules-and-adaptive-learning-rate-methods-for-deep-learning-2c8f433990d1

        if diz['tipo_di_decrescita'] == 'lineare':
            lr = diz['lr_iniziale'] + (diz['lr_minimo'] - diz['lr_iniziale']) / (diz['max_epoche'] - diz['n_epoche_al_minimo']) * epoch
            lr = np.clip(lr, a_min=diz['lr_minimo'], a_max=diz['lr_iniziale'])

        elif diz['tipo_di_decrescita'] == 'esponenziale':
            lr = diz['lr_iniziale'] * ((diz['lr_minimo'] / diz['lr_iniziale']) ** (1 / (diz['max_epoche'] - diz['n_epoche_al_minimo']))) ** epoch
            lr = np.clip(lr, a_min=diz['lr_minimo'], a_max=diz['lr_iniziale'])

        elif diz['tipo_di_decrescita'] == 'esponenziale_sinusoidale':
            alpha = 0.09
            beta = 0.2
            T = 4
            b = 0.1
            esp = math.e
            fattore_per_corr_il_massimo = 0.36
            # per anticipare il minimo diminuisci T o aumenta alpha

            lr = diz['lr_iniziale'] * fattore_per_corr_il_massimo * esp ** (-alpha * epoch / T) * (np.sin(beta * (epoch / (b * 2 * math.pi))) + esp ** (-alpha * epoch / T) + 1)
            lr = np.clip(lr, a_min=diz['lr_minimo'], a_max=diz['lr_iniziale'])

        if not os.path.exists(f'{cartella_output}/funzione_learning_rate_{cla_reg}.png'):
            plotta_learning_rate_customizzato(cla_reg, cartella_output, diz['tipo_di_decrescita'], diz['lr_iniziale'], diz['lr_minimo'], diz['max_epoche'], diz['n_epoche_al_minimo'])

        return lr

    return f_decrescita_esp_LR

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

# Funzione di Temperature Scaling
def temperature_scaling(p, T):
    logits = np.log(p / (1 - p))
    return expit(logits / T)

# Funzione per trovare la temperatura ottimale
def nll_loss(T, p, y_true):
    calibrated_probs = temperature_scaling(p, T)
    return -np.mean(y_true * np.log(calibrated_probs) + (1 - y_true) * np.log(1 - calibrated_probs))

def f_ricalibrazione_temperature_scaling(previsione_scalibrata, y_true, cartella_output=False):
    """Funzione per la ricalibrazione che usa il Temperature Scaling."""
    initial_temperature = 1
    
    T_opt = minimize(nll_loss, initial_temperature, args=(previsione_scalibrata, y_true.values), bounds=[(0.5, 5.0)]).x[0]

    if cartella_output:
        pd.DataFrame(T_opt, index=[0], columns=['T_opt']).to_csv(f'{cartella_output}/df_T_opt.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    return temperature_scaling(previsione_scalibrata, T_opt)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
