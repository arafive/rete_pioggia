"""daniele.carnevale, data di creazione: Mon Aug  5 11:50:12 2024."""

import os
import ast
import math
import time
import copy
import pickle
import imblearn
import configparser

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tabulate import tabulate
from itertools import product
from datetime import timedelta
from collections import Counter
from denseweight import DenseWeight

from tensorflow import constant as tf_constant
from tensorflow.keras.utils import model_to_dot
from tensorflow.keras.initializers import Constant
from tensorflow.keras.layers import ReLU
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Add
from tensorflow.keras.layers import PReLU
from tensorflow.keras.models import load_model
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import LearningRateScheduler
from tensorflow.keras.backend import epsilon
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.losses import Huber
from tensorflow.keras.losses import Hinge
from tensorflow.keras.losses import BinaryFocalCrossentropy
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.losses import MeanAbsoluteError

from sklearn.utils import shuffle
from sklearn.utils import resample
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import jaccard_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble._forest import _generate_unsampled_indices
from sklearn.ensemble._forest import _generate_sample_indices

from matplotlib import font_manager
font_files = font_manager.findSystemFonts(fontpaths='./Helvetica')
for font_file in font_files:
    font_manager.fontManager.addfont(font_file)
    
plt.rc('font', family='Helvetica', weight='normal', size=8)

if os.uname()[1] != 'skaftafell' and 'lenovo' not in os.uname()[1]:
    print('\n>>> Disattivo il GUI backend di matplotlib <<<')
    import matplotlib
    matplotlib.use('Agg')

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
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

    print(str_output)
    
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_printa_tempo_trascorso(t_inizio, t_fine, nota=False):
    """Printa il tempo trascorso."""
    elapsed_tempo = timedelta(seconds=t_fine-t_inizio)
    
    giorni = f'{elapsed_tempo.days:01}'
    ore = f'{elapsed_tempo.seconds//3600:02}'
    minuti = f'{elapsed_tempo.seconds//60%60:02}'
    secondi = f'{elapsed_tempo.seconds%60:02}'
    millisecondi = elapsed_tempo.microseconds/1000
    
    msg = f'\n>>> {int(secondi)}.{int(millisecondi)} sec'

    if int(minuti) > 0:
        msg = f'\n>>> {minuti}:{secondi} min'
    
    if int(ore) > 0:
        msg = f'\n>>> {ore}:{minuti}:{secondi} ore'
    
    if int(giorni) > 0:
        if int(giorni) == 1:
            msg = f'\n>>> {giorni} giorno, {ore}:{minuti}:{secondi} ore'
        else:
            msg = f'\n>>> {giorni} giorni, {ore}:{minuti}:{secondi} ore'
    
    if nota:
        msg = msg[:4] + f' {nota}: ' + msg[5:]
        
    print(msg)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_crea_cartella(percorso_cartella):
    """Crea una cartella, printa per conferma e ritorna il percorso passato."""
    os.makedirs(percorso_cartella, exist_ok=True)
    print(f'\n    Creata cartella {percorso_cartella}\n')

    return percorso_cartella

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_copia_script_originali(lista_script, destinazione):
    """Copio gli scipt serviti al processo."""
    for i in lista_script:
        comando = f'cp {i} {destinazione}/.'
        os.system(comando)
        
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
       
def f_creazione_df_feature(cartella, nome):
    """Ritorna il dataframe delle feature dei modelli e degli indici associati."""
    df_feature = pd.read_pickle(f'{cartella}/{nome}.pkl')
    df_feature = ((df_feature.replace({-9999: np.nan})) / 100).dropna()
    df_indici  = pd.DataFrame(np.arange(0, len(df_feature)), columns=['indici'], index=df_feature.index)

    return df_feature, df_indici

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_creazione_df_osservati(df_feature, config):
    """Ritorna i dataframe degli osservati per la regressione e la classificazione."""
    df_osservato_reg_orig = df_feature.pop(config.get('COMMON', 'colonna_variabile_da_prevedere'))
    
    try:
        if int(config.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')) == 0:
            df_osservato_cla = df_osservato_reg_orig.apply(lambda x: 0 if (x == 0) else 1).astype(int)
        else:
            valore_percentile_pioggia = np.round(pd.read_csv('./plot/studio_percentili_osservati_medie.csv', index_col=0).loc[int(config.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla')), 'media'], 2)
            df_osservato_cla = df_osservato_reg_orig.apply(lambda x: 1 if (x >= valore_percentile_pioggia) else 0).astype(int)
            print(f"\n'percentile_di_soglia_pioggia_minima_cla' = {int(config.get('TRAINING', 'percentile_di_soglia_pioggia_minima_cla'))} -> {valore_percentile_pioggia}\n")
    except configparser.NoOptionError:
        df_osservato_cla = df_osservato_reg_orig.apply(lambda x: 0 if (x == 0) else 1).astype(int) # l'osservato o e è oppure >= 0.2

    return df_osservato_reg_orig, df_osservato_cla

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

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

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_creazione_combo_hyperparameter(dizionario):
    """Ritorna un dizionario con tutte le combinazioni di hyperparameter per il tuning."""
    chiavi = list(dizionario.keys())
    combinazioni = list(product(*list(dizionario.values())))
    lista_dict_combinazioni = []
    for combo in combinazioni:
        lista_dict_combinazioni.append({chiavi[i]: combo[i] for i in range(len(chiavi))})

    return lista_dict_combinazioni

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_ricalibrazione_Caplin(beta_1, previsione_scalibrata, cartella_output=False):
    """Funzione per la ricalibrazione usando i pesi Caplin."""
    if cartella_output:
        pd.DataFrame(beta_1, index=[0], columns=['beta_1']).to_csv(f'{cartella_output}/df_beta_1.csv', index=True, header=True, mode='w', na_rep=np.nan)

    return (1 - beta_1) * previsione_scalibrata / (beta_1 + (1 - 2 * beta_1) * previsione_scalibrata)

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_plot_TF_model(modello, nome_file, dir_out, nome_font='Helvetica', pop_up_plot=False):
    """Salva il modello in png."""
    # !!! Dovevo installare "sudo apt install graphviz"
    # Su Rocky era già installato

    dot = model_to_dot(modello, show_shapes=True, show_dtype=True, show_layer_names=True, show_layer_activations=True, dpi=300)
    
    dot.set_graph_defaults(fontname=nome_font)
    
    for node in dot.get_nodes():
        if node.get_label():
            node.set_fontname(nome_font)
    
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

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #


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

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_initial_bias_cla(y_cla, config):
    """Funzione per inizializzare il bias del classificatore."""
    print(f"\n'bias_init_cla' = {config.getboolean('TRAINING', 'bias_init_cla')}\n")
    # Vedi https://www.tensorflow.org/tutorials/structured_data/imbalanced_data?hl=it
    return Constant(np.log([len(y_cla[y_cla == 1]) / len(y_cla[y_cla == 0])]))

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_controllo_param_vs_sample(modello, X_train):
    """Funzione per printare il numero di parametri e il numero di sample."""
    # print(modello.summary())
    param_trainabili = sum(math.prod(w.shape) for w in modello.trainable_weights)
    # Il numero dei parametri deve essere circa uguale al numero dei sample (len(X_train_cla))
    print(f'\nNumero di parametri trainabili: {param_trainabili}')
    print(f'Numero di sample:               {len(X_train)}\n')
    
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_predict_modello(modello, X):
    """Ritorna il predict del modello sul dataset X."""
    predict = modello.predict(X, verbose=0).squeeze()
    return predict

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_confronta_liste_di_array(listA, listB, atol=1e-8):
    """Confronto due liste di array per vedere se sono uguali o no."""
    if len(listA) != len(listB):
        return False
    
    for arrA, arrB in zip(listA, listB):
        if not np.allclose(arrA, arrB, atol=atol):
            return False
    
    return True

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_applica_scaler(df_X_train, df_X_val, df_y_train, df_y_val, config=None, cla_reg=None):
    """Funzione per applicare e ritornare gli scaler."""
    if cla_reg == 'cla':
        (scaler_X := MinMaxScaler(feature_range=(0, 1))) if config.get('TRAINING', 'tipo_di_scaler_cla') == 'MinMaxScaler' else (scaler_X := StandardScaler())
    elif cla_reg == 'reg':
        (scaler_X := MinMaxScaler(feature_range=(0, 1))) if config.get('TRAINING', 'tipo_di_scaler_target_reg') == 'MinMaxScaler' else (scaler_X := StandardScaler())
        
    X_train = scaler_X.fit_transform(df_X_train)
    X_val   = scaler_X.transform(df_X_val)

    if cla_reg == 'reg' and config.getboolean('TRAINING', 'scalo_il_target_reg'):
        (scaler_y := MinMaxScaler(feature_range=(0, 1))) if config.get('TRAINING', 'tipo_di_scaler_feature_reg') == 'MinMaxScaler' else (scaler_y := StandardScaler())
        y_train = scaler_y.fit_transform(np.reshape(df_y_train.values, (df_y_train.shape[0], 1))).squeeze()
        y_val   = scaler_y.transform(np.reshape(df_y_val.values, (df_y_val.shape[0], 1))).squeeze()
    else:
        scaler_y = None
        y_train = df_y_train.values
        y_val = df_y_val.values

    return X_train, X_val, y_train, y_val, scaler_X, scaler_y

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_salvo_plot_training(history, titolo=None, path_salvataggio=None):
    """Salvo il plot del training."""
    df_history = pd.DataFrame(history.history)
    df_history.plot()
    plt.title(titolo)
    plt.savefig(path_salvataggio, dpi=300, format='png', bbox_inches='tight')
    plt.close()

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def metrica_sbilanciamento_binario_2(df):
    """Calcolo della metrica di sbilanciamento per 2 classi.
    
    https://stats.stackexchange.com/questions/239973/a-general-measure-of-data-set-imbalance
        
    0 -> perfettamente bilanciato
    1 -> totalmente sbilanciato

    Parameters
    ----------
    df : Dataframe
        Dataframe ad una colonna.

    Returns
    -------
    sbilanciamento : float
        L'indice di sbilanciamento
    conteggio : float
        Quanti elementi ha una classe e quanti l'altra

    """
    conteggio = pd.Series(df.squeeze()).value_counts()
    sbilanciamento = np.round((conteggio.max() - conteggio.min()) / (conteggio.sum() - 2), 3)
    conteggio = (conteggio / len(df)).round(6)
    
    return sbilanciamento, conteggio

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_bilancia_cla(df_X, df_y, df_indici, config, classe_mag=0, classe_min=1):
    """Ritorna dei dataframe bilanciati. Per la pioggia classe_mag = 0 e classe_min = 1.

    Dataframe originale:
        [0000000000000000000000000000000000000000000000000000000]
        [111111111]

    Undersampling: Il numero dei sample della classe maggioritaria viene ridotto fino ad avere lo stesso numero di sample della classe minoritaria.
        Il ricampionamento dei sample della classe maggioritaria è fatto SENZA resampling.

        [000000000]
        [111111111]

    Oversampling: Il numero dei sample della classe minoritaria viene aumentato fino ad avere lo stesso numero di sample della classe maggioritaria.
        Il ricampionamento dei sample della classe minoritaria è fatto, ovviamente, CON resampling.

        [0000000000000000000000000000000000000000000000000000000]
        [1111111111111111111111111111111111111111111111111111111]

    Se il dataset originale (df_X_train_cla) ha N sample, il dataset bilanciato
    avrà N/2 di sample di pioggia (1) e N/2 di sample di non pioggia (0).

    Per delle funzioni più complete vedi la reposiory github di ego nello script
    funzioni.py: riprendi le funzioni metrica_sbilanciamento_binario_2 e f_bilanciamento
    Ricorda che a f_bilanciamento i -1 vanno sostituiti con 0

    Anche il validation deve essere bilanciato? -> No deve rimanere sblianciato (Andrea)
    """
    print('\nBILANCIO IL DATASET DI TRAINING DEL CLASSIFICAZIONE\n')
    df_tmp = pd.concat([df_X, df_y, df_indici], axis=1)

    df_classe_min = df_tmp[df_tmp[config.get('COMMON', 'colonna_variabile_da_prevedere')] == classe_min]
    df_classe_mag = df_tmp[df_tmp[config.get('COMMON', 'colonna_variabile_da_prevedere')] == classe_mag]

    if config.get('TRAINING', 'tipo_di_bilanciamento_cla') == 'under':
        lunghezza_finale = df_classe_min.shape[0]
        df_mag_sample = df_classe_mag.sample(n=lunghezza_finale, replace=False, random_state=int(config.get('COMMON', 'seed')))
        df_bilanciato = pd.concat([df_mag_sample, df_classe_min], axis=0)
        df_bilanciato = shuffle(df_bilanciato, random_state=int(config.get('COMMON', 'seed')))

    elif config.get('TRAINING', 'tipo_di_bilanciamento_cla') == 'over':
        lunghezza_finale = df_classe_mag.shape[0]
        df_min_sample = df_classe_min.sample(n=lunghezza_finale, replace=True, random_state=int(config.get('COMMON', 'seed')))
        df_bilanciato = pd.concat([df_classe_mag, df_min_sample], axis=0)
        df_bilanciato = shuffle(df_bilanciato, random_state=int(config.get('COMMON', 'seed')))

    df_X = copy.copy(df_bilanciato)
    df_y = df_X.pop(config.get('COMMON', 'colonna_variabile_da_prevedere'))
    df_indici = df_X.pop('indici')

    return df_X, df_y, df_indici

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_pesi_classi_cla(df_osservato_reg_orig, df_indici_train_cla, y_train_cla, df_sbil_train, df_y_train_cla, config):
    """Ritorna i pesi per il classificatore."""
    print(f"\n'pesi_classi_cla' = {config.getboolean('TRAINING', 'pesi_classi_cla')}\n")
    
    beta_1 = None
    cumulate_train_cla = df_osservato_reg_orig.iloc[df_indici_train_cla.values.squeeze()]
    norm_pesi = MinMaxScaler(feature_range=(0.2, 0.8))
    
    metodo_pesi_cla      = config.get('TRAINING', 'metodo_pesi_cla')
    modo_peso_classi_cla = config.get('TRAINING', 'modo_peso_classi_cla')

    if metodo_pesi_cla == 'peso_maggiore_alle_piogge_deboli' and modo_peso_classi_cla == 'sample_weight':
        # Test pensato da Andrea per vedere se il problema delle precipitazioni deboli è risolvibile
        pesi = norm_pesi.fit_transform((np.where(cumulate_train_cla == 0, 1, 0.2 / cumulate_train_cla)).reshape(-1, 1)).squeeze()

    elif metodo_pesi_cla == 'peso_maggiore_alle_piogge_forti' and modo_peso_classi_cla == 'sample_weight':
        pesi = norm_pesi.fit_transform((cumulate_train_cla ** float(config.get('TRAINING', 'esp_pesi_cumulata_cla'))).values.reshape(-1, 1)).squeeze()

    elif metodo_pesi_cla == 'denseweight' and modo_peso_classi_cla == 'sample_weight':
        # https://github.com/SteiMi/denseweight
        # https://datascience.stackexchange.com/questions/41208/how-to-weight-loss-in-regression
        dw = DenseWeight(alpha=1) # più è grande alpha, più peso si da agli valori alti.
        pesi = dw.fit(cumulate_train_cla.values)

    elif metodo_pesi_cla == 'sklearn' and modo_peso_classi_cla == 'class_weight':
        # Metodo comune usanto anche nei tutorial TF
        array_pesi = compute_class_weight(class_weight='balanced', classes=[0, 1], y=y_train_cla)
        pesi = {0: array_pesi[0], 1: array_pesi[1]}

    elif metodo_pesi_cla == 'prevalenza' and modo_peso_classi_cla == 'class_weight':
        # Metodo basato sulle prevalenze
        pesi = {0: df_sbil_train.loc[1, 'y_train_cla'], 1: df_sbil_train.loc[0, 'y_train_cla']}
        
    elif metodo_pesi_cla == 'Caplin_arXiv_2022' and modo_peso_classi_cla == 'class_weight':
        # https://urlsand.esvalabs.com/?u=https%3A%2F%2Farxiv.org%2Fpdf%2F2205.04613&e=cbfae827&h=2e08ba0c&f=y&p=y
        # I pesi sono identici a quelli con il metodo 'prevalenza'. beta_1 deve essere in [0,1]
        # Questi pesi si possono usare soltanto se la loss è la binary_crossentropy.
        beta_1 = len(df_y_train_cla[df_y_train_cla == 0]) / len(df_y_train_cla)
        pesi = {0: round(1 - beta_1, 4), 1: round(beta_1, 4)}

    else:
        print(f'metodo_pesi_cla = {metodo_pesi_cla}')
        print(f'modo_peso_classi_cla = {modo_peso_classi_cla}')
        print(f"esp_pesi_cumulata_cla = {float(config.get('TRAINING', 'esp_pesi_cumulata_cla'))}")
        print('Setto beta_1 == None e pesi == None')
        return None, None

    print(f"\n*** Pesi del classificatore con il metodo {config.get('TRAINING', 'metodo_pesi_cla')}:\n{pesi}\n")

    return beta_1, pesi

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_pesi_classi_reg(config, df_y_train):
    """Dare i pesi per il training del reressore."""
    print(f"\n'pesi_cumulate_reg' = {config.getboolean('TRAINING', 'pesi_cumulate_reg')}\n")
    norm_pesi = MinMaxScaler(feature_range=(0, 1))

    if config.get('TRAINING', 'metodo_pesi_reg') == 'cumulata':
        pesi = norm_pesi.fit_transform((df_y_train ** float(config.get('TRAINING', 'esp_pesi_cumulata_reg'))).values.reshape(-1, 1)).squeeze()

    elif config.get('TRAINING', 'metodo_pesi_reg') == 'peso_maggiore_alle_piogge_deboli':
        # In realtà df_y_train == 0 non può succedere se prendo i TP o tutti gli istanti di pioggia, ma può succedere negli altri casi.
        pesi = norm_pesi.fit_transform((np.where(df_y_train == 0, 1, 0.2 / df_y_train)).reshape(-1, 1)).squeeze()

    elif config.get('TRAINING', 'metodo_pesi_reg') == 'denseweight':
        dw = DenseWeight(alpha=1) # più è grande alpha, più peso si da agli valori alti.
        pesi = dw.fit(df_y_train.values.squeeze())

    return pesi

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_param_fit(config, pesi, cla_reg=None, verbose=2, dict_combo=False):
    """Funzione per il fit."""
    param_fit = {}

    param_fit['verbose'] = verbose
    param_fit['shuffle'] = True
    param_fit['epochs'] = int(config.get('TRAINING', f'epoche_senza_tuning_{cla_reg}'))
    param_fit['batch_size'] = int(config.get('TRAINING', f'batch_size_senza_tuning_{cla_reg}'))
    
    if cla_reg == 'cla':
        param_fit[config.get('TRAINING', f'modo_peso_classi_{cla_reg}')] = pesi
    elif cla_reg == 'reg':
        param_fit['sample_weight'] = pesi

    if dict_combo:
        param_fit['batch_size'] = dict_combo['batch_size']
        
    print(f"\nparam_fit_{cla_reg}:\n{tabulate(pd.DataFrame.from_dict(param_fit, orient='index'), tablefmt='simple', headers='keys')}\n")

    return param_fit

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_param_early_stopping(config, cla_reg=None, verbose=2):
    """Funzione per i parametri del early stopping callback."""
    dict_mode = {'val_loss': 'min', 'val_auc': 'max'}
    param_early_stopping = {}

    param_early_stopping['monitor']          = config.get('TRAINING', f'monitora_early_stop_{cla_reg}')
    param_early_stopping['patience']         = int(config.get('TRAINING', f'monitora_patience_early_stop_{cla_reg}'))
    param_early_stopping['verbose']          = verbose
    param_early_stopping['start_from_epoch'] = int(config.get('TRAINING', f'monitora_start_from_epoch_early_stop_{cla_reg}'))
    param_early_stopping['mode']             = dict_mode[config.get('TRAINING', f'monitora_early_stop_{cla_reg}')]
    param_early_stopping['baseline']         = None
    param_early_stopping['restore_best_weights'] = True
    
    print(f"\nparam_early_stopping_{cla_reg}:\n{tabulate(pd.DataFrame.from_dict(param_early_stopping, orient='index'), tablefmt='simple', headers='keys')}\n")

    return param_early_stopping

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_param_reduce_lr(config, cla_reg=None, verbose=2, dict_combo=False):
    """Funzione per i parametri del reduce learning rate callback."""
    dict_mode = {'val_loss': 'min', 'val_auc': 'max'}
    param_reduce_lr = {}

    param_reduce_lr['monitor'] = config.get('TRAINING', f'monitora_reduce_lr_{cla_reg}')
    param_reduce_lr['factor'] = float(config.get('TRAINING', f'monitora_factor_reduce_lr_{cla_reg}'))
    param_reduce_lr['patience'] = int(config.get('TRAINING', f'monitora_patience_reduce_lr_{cla_reg}'))
    param_reduce_lr['verbose'] = verbose
    param_reduce_lr['mode'] = dict_mode[config.get('TRAINING', f'monitora_reduce_lr_{cla_reg}')]
    param_reduce_lr['min_delta'] = float(config.get('TRAINING', f'lr_senza_tuning_{cla_reg}'))
    param_reduce_lr['min_lr'] = float(config.get('TRAINING', f'monitora_min_lr_reduce_lr_{cla_reg}'))

    if dict_combo:
        param_reduce_lr['min_delta'] = dict_combo['learning_rate']
        
    print(f"\nparam_reduce_lr_{cla_reg}:\n{tabulate(pd.DataFrame.from_dict(param_reduce_lr, orient='index'), tablefmt='simple', headers='keys')}\n")

    return param_reduce_lr

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_fit_modello(modello, X_train, X_val, y_train, y_val, lista_callbacks, param_fit, cla_reg=None, cartella_output=None, nota=None):
    """Funzione per il fit del modello."""
    history = modello.fit(x=X_train,
                          y=y_train,
                          validation_data=(X_val, y_val),
                          callbacks=lista_callbacks,
                          **param_fit)

    if cartella_output is not None:
        f_salvo_plot_training(history, titolo=f'{cla_reg.capitalize()} - {nota}', path_salvataggio=f'{cartella_output}/history_{cla_reg}.png')
        pd.DataFrame(history.history).to_csv(f'{cartella_output}/history_{cla_reg}.csv')

    return history, modello

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_cerco_la_soglia_migliore(predict_cla, df_osservato_cla, config, cartella_output=None):
    """Ritorna la soglia migliore per la classificazione post-training."""
    print(f"\nCERCO LA SOGLIA MIGLIORE CON: {ast.literal_eval(config.get('TRAINING', 'metrica_soglia_migliore_cla'))}\n")

    soglie_da_valutare = np.round(np.arange(0, 1 + 0.01, 0.01), 2)
    df_score = pd.DataFrame(index=soglie_da_valutare)

    if config.getboolean('TRAINING', 'cerco_la_soglia_migliore_cla'):

        conteggio_osservato = pd.Series(df_osservato_cla.squeeze()).value_counts()

        auc = average_precision_score(df_osservato_cla.values.squeeze(), predict_cla)

        for soglia in soglie_da_valutare:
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

            df_score.loc[soglia, 'f1-score[1]']     = f1_score_1
            df_score.loc[soglia, 'precision[1]']    = precision_1
            df_score.loc[soglia, 'recall[1]']       = recall_1
            df_score.loc[soglia, 'precision[1]+recall[1]'] = precision_1 + recall_1
            df_score.loc[soglia, 'accuracy']        = accuracy
            df_score.loc[soglia, 'tss']             = tss
            df_score.loc[soglia, 'auc']             = auc
            df_score.loc[soglia, 'diff_prevalenza'] = diff_prevalenza
            
        if ast.literal_eval(config.get('TRAINING', 'metrica_soglia_migliore_cla')) == 'diff_prevalenza':
            soglia_migliore = df_score[ast.literal_eval(config.get('TRAINING', 'metrica_soglia_migliore_cla'))].idxmin(skipna=True)
        else:
            soglia_migliore = df_score[ast.literal_eval(config.get('TRAINING', 'metrica_soglia_migliore_cla'))].idxmax(skipna=True)
            
        df_score.to_csv(f'{cartella_output}/df_score_soglia_migliore.csv', index=True, header=True, mode='w', na_rep=np.nan)
        pd.DataFrame(soglia_migliore, index=[0], columns=['soglia_migliore']).to_csv(f'{cartella_output}/df_soglia_migliore.csv', index=True, header=True, mode='w', na_rep=np.nan)

    else:
        
        df_score = None
        soglia_migliore = float(config.get('TRAINING', 'valore_predefinito_soglia_cla'))
        pd.DataFrame(soglia_migliore, index=[0], columns=['soglia_migliore']).to_csv(f'{cartella_output}/df_soglia_migliore.csv', index=True, header=True, mode='w', na_rep=np.nan)

    return df_score, soglia_migliore

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_seleziono_classificatore_migliore(modo, dict_risultati_tunining, cartella, X_train_val, df_osservato):
    """Ritorna il miglior classificatore e un predict con la soglia migliore trovata (o decisa) prima per avere una previsione che serve per prendere gli istanti del regressore."""
    df_indici_modello_migliore = pd.DataFrame(np.nan, index=dict_risultati_tunining.keys(), columns=['indice_modello_migliore', 'soglia_migliore'])

    for n, risultato in dict_risultati_tunining.items():
        r = risultato['df_report_cla_val_train']

        if modo == 'Accuracy più alta':
            indice_modello_migliore = r['accuracy'][0]
            s_migliore = risultato['soglia_migliore']

        elif modo == 'f1-score[1] più alto':
            indice_modello_migliore = r.loc['f1-score', '1']
            s_migliore = risultato['soglia_migliore']

        elif modo == 'f1-score[0] * f1-score[1] più alto':
            indice_modello_migliore = r.loc['f1-score', '0'] * r.loc['f1-score', '1']
            s_migliore = risultato['soglia_migliore']

        elif modo == 'precision[1] * recall[1] * f1-score[1] più alto':
            indice_modello_migliore = np.prod(r['1'].values)
            s_migliore = risultato['soglia_migliore']

        elif modo == 'Prodotto di tutto il report più alto':
            indice_modello_migliore = np.prod(r.values)
            s_migliore = risultato['soglia_migliore']

        df_indici_modello_migliore.loc[n, 'indice_modello_migliore'] = indice_modello_migliore
        df_indici_modello_migliore.loc[n, 'soglia_migliore'] = s_migliore

    df_indici_modello_migliore = df_indici_modello_migliore.sort_values('indice_modello_migliore', ascending=False)
    n_combo_tuning_migliore = df_indici_modello_migliore.index[0]

    # print('\nMODELLO DI CLASSIFICAZIONE MIGLIORE\n')
    modello = load_model(f'{cartella}/tuning_cla/combo_{n_combo_tuning_migliore}/modello_cla.keras', custom_objects={'SOL': SOL, 'SOL_': SOL, 'dice_loss': f_modello_rete})

    os.system(f'cp {cartella}/tuning_cla/combo_{n_combo_tuning_migliore}/* {cartella}/.')
    df_indici_modello_migliore.to_csv(f'{cartella}/tuning_cla/df_indici_modello_migliore.csv', index=True, header=True, mode='w', na_rep=np.nan)
    pickle.dump(dict_risultati_tunining, open(f'{cartella}/tuning_cla/dict_risultati_tunining.pkl', 'wb'))

    predict_cla                        = modello.predict(X_train_val, verbose=0).squeeze()
    predict_cla_con_soglia_migliore    = np.where(predict_cla > df_indici_modello_migliore.iloc[0].loc['soglia_migliore'], 1, 0).squeeze()
    df_predict_cla_con_soglia_migliore = pd.DataFrame(predict_cla_con_soglia_migliore, index=df_osservato.index, columns=['predict_cla_con_soglia_migliore'])

    os.system(f'rm -rf {cartella}/tuning_cla/combo_*') # Tolgo i tuning perché altrimenti lo spazio disco esplode

    return modello, df_predict_cla_con_soglia_migliore

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_prendo_istanti_per_regressore(config, obs_cla, obs_reg, predict_soglia_train_val_cla, feature, indici):
    """Prendo gli istanti su cui allenerò il regressore."""
    v        = config.get('COMMON', 'colonna_variabile_da_prevedere')
    cosa_uso = config.get('TRAINING', 'cosa_uso_per_il_regressore_reg')
    
    if cosa_uso == 'uso_tutto':
        istanti_per_regressore = indici
    
    elif cosa_uso == 'uso_i_TP':
        df_tmp = pd.concat([obs_cla, predict_soglia_train_val_cla, indici], axis=1)
        istanti_per_regressore = df_tmp[(df_tmp[v] == 1.0) & (df_tmp['predict_cla_con_soglia_migliore'] == 1.0)]
        
    elif cosa_uso == 'uso_i_P':
        df_tmp = pd.concat([predict_soglia_train_val_cla, indici], axis=1)
        istanti_per_regressore = df_tmp[df_tmp['predict_cla_con_soglia_migliore'] == 1.0]
        
    elif cosa_uso  == 'uso_istanti_pioggia_osservata':
        df_tmp = pd.concat([obs_cla, indici], axis=1)
        istanti_per_regressore = df_tmp[df_tmp[v] == 1.0]
        
    if cosa_uso == 'TP_50+Random_TN_50':
        df_tmp = pd.concat([obs_cla, predict_soglia_train_val_cla, indici], axis=1)
        
        df_istanti_TP = df_tmp[(df_tmp[v] == 1.0) & (df_tmp['predict_cla_con_soglia_migliore'] == 1.0)]
        df_istanti_TN = df_tmp[(df_tmp[v] == 0.0) & (df_tmp['predict_cla_con_soglia_migliore'] == 0.0)]
        df_istanti_TN = df_istanti_TN.sample(n=int(df_istanti_TP.shape[0]), replace=False, random_state=int(config.get('COMMON', 'seed')))
        istanti_per_regressore = pd.concat([df_istanti_TN, df_istanti_TP], axis=0)
        
    elif cosa_uso.startswith('percentili') and cosa_uso.endswith('ECMWF'):
        pioggia_ECMWF = feature['pioggia_A_ECMWF']
        
        df_tmp = pd.concat([pioggia_ECMWF, indici], axis=1)
        range_percentili = cosa_uso.split('_')[1].split('-')
        
        percentili = np.percentile(pioggia_ECMWF[pioggia_ECMWF >= 0.2].values, np.arange(0, 101, 1), method='averaged_inverted_cdf')
        p0 = percentili[int(range_percentili[0])]
        p1 = percentili[int(range_percentili[1])]
        
        print(f'\nPercentile {int(range_percentili[0])} di ECMWF: {np.round(p0, 3)}')
        print(f'Percentile {int(range_percentili[1])} di ECMWF: {np.round(p1, 3)}\n')
        
        istanti_per_regressore = df_tmp[(df_tmp['pioggia_A_ECMWF'] >= p0) & (df_tmp['pioggia_A_ECMWF'] < p1)]
        
    print(f'\n    Per la regressione rimane il {np.round(istanti_per_regressore.shape[0] / obs_cla.shape[0] * 100, 1)}% dei dati usati per la classificazione.\n')
    
    return istanti_per_regressore
    
# def f_prendo_istanti_per_regressore(config, df_osservato_cla, df_concat_istanti_per_regressore):
#     """Prendo gli istanti su cui allenerò il regressore."""
#     v        = config.get('COMMON', 'colonna_variabile_da_prevedere')
#     cosa_uso = config.get('TRAINING', 'cosa_uso_per_il_regressore_reg')
    
#     if cosa_uso == 'uso_tutto':
#         df_istanti_per_regressore = df_concat_istanti_per_regressore

#     if cosa_uso == 'uso_i_TP':
#         df_istanti_per_regressore = df_concat_istanti_per_regressore[(df_concat_istanti_per_regressore[v] == 1.0) & (df_concat_istanti_per_regressore['predict_cla_con_soglia_migliore'] == 1.0)]

#     if cosa_uso  == 'uso_i_P':
#         df_istanti_per_regressore = df_concat_istanti_per_regressore[df_concat_istanti_per_regressore['predict_cla_con_soglia_migliore'] == 1.0]

#     if cosa_uso  == 'uso_istanti_pioggia_osservata':
#         df_istanti_per_regressore = df_concat_istanti_per_regressore[df_concat_istanti_per_regressore[v] == 1.0]

#     if cosa_uso == 'TP_50+Random_TN_50':
#         df_istanti_TP = df_concat_istanti_per_regressore[(df_concat_istanti_per_regressore[v] == 1.0) & (df_concat_istanti_per_regressore['predict_cla_con_soglia_migliore'] == 1.0)]
#         df_istanti_TN = df_concat_istanti_per_regressore[(df_concat_istanti_per_regressore[v] == 0.0) & (df_concat_istanti_per_regressore['predict_cla_con_soglia_migliore'] == 0.0)]
#         df_istanti_TN = df_istanti_TN.sample(n=int(df_istanti_TP.shape[0]), replace=False, random_state=int(config.get('COMMON', 'seed')))
#         df_istanti_per_regressore = pd.concat([df_istanti_TN, df_istanti_TP], axis=0)

#     print(f'\n    Per la regressione rimane il {np.round(df_istanti_per_regressore.shape[0] / df_osservato_cla.shape[0] * 100, 1)}% dei dati usati per la classificazione.\n')

#     return df_istanti_per_regressore

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_cambio_bias_init_reg(modello, dove_bias_init_reg, valore_bias_init_reg, scaler_y_reg, config):
    """Funzione per la definizione del bias nel regressore."""
    print(f"'bias_init_reg' = {config.get('TRAINING', 'bias_init_reg')}")
    print(f"'dove_bias_init_reg' = {dove_bias_init_reg}")
    act_fun_originale_cla = modello.layers[-1].activation
    bias_originale_cla = np.array(modello.layers[-1].bias[0])
    
    if scaler_y_reg is not None:
        valore_bias_init_reg = scaler_y_reg.fit_transform(np.array(valore_bias_init_reg).reshape(1, -1))[0][0]
    
    if dove_bias_init_reg == 'bias':
        modello.layers[-1].bias.assign(tf_constant(valore_bias_init_reg, shape=modello.layers[-1].bias.shape, dtype=modello.layers[-1].bias.dtype))
        assert bias_originale_cla != np.array(modello.layers[-1].bias[0])
    
    elif dove_bias_init_reg == 'relu':
        modello.layers[-1].bias.assign(tf_constant(0, shape=modello.layers[-1].bias.shape, dtype=modello.layers[-1].bias.dtype))
        modello.layers[-1].activation = ReLU(threshold=valore_bias_init_reg)
        assert act_fun_originale_cla != modello.layers[-1].activation
        
    return modello

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_creazione_liste_beta1(config, beta_1):
    """Funzione per la creazione delle liste di beta1 per il tuning."""
    if config.get('TRAINING', 'valore_centrale_Caplin_cla') == 'prevalenza':
        print(f'\nvalore beta_1 grezzo: {beta_1}')
        # mi muovo sù e giù con un passo pari al 2.5% del valore della prevalenza, con 5 passi giù e 5 sù, troncando se ci sono valori > 1
        lista_beta1_orig = np.arange(beta_1 - (beta_1 * 0.025) * 5, beta_1 + (beta_1 * 0.025 * 2) * 5, beta_1 * 0.025)
        lista_beta1_orig = lista_beta1_orig[lista_beta1_orig < 1]
        
        lista_beta1 = np.round(lista_beta1_orig, 2)
    
        if len(set(lista_beta1)) != len(lista_beta1_orig):
            lista_beta1 = np.round(lista_beta1_orig, 3)
        
            if len(set(lista_beta1)) != len(lista_beta1_orig):
                lista_beta1 = np.round(lista_beta1_orig, 4)
                
        lista_beta1 = list(lista_beta1)
    
    else:
        lista_beta1 = ast.literal_eval(config.get('TRAINING', 'valori_beta1_Caplin_cla'))
        
        print(f'lista_beta1 : {lista_beta1}\n')
        
    return lista_beta1

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_tuning_beta1(config, beta_1, cartella, X_train, X_val, y_train, y_val, initial_bias, lista_callbacks, param_fit, scaler, X_train_val, df_osservato, cartella_tuning_Caplin, cartella_output_training_k):
    """Funzione di tuning con liste di beta1."""
    lista_beta1 = f_creazione_liste_beta1(config, beta_1)
    
    df_tuning_beta_1 = pd.DataFrame(np.nan, index=lista_beta1, columns=['auc'])
    df_tuning_beta_1.index.name = 'beta_1'
    
    for combo_b1, b1 in enumerate(lista_beta1):
        cartella_beta1_tuning_combo = f_crea_cartella(f'{cartella_tuning_Caplin}/combo_{combo_b1}')
    
        f_log_ciclo_for([['TUNING DI beta_1 ', b1, lista_beta1]])
        param_fit['class_weight'] = {0: 1 - b1, 1: b1}
    
        modello = f_modello_rete(shape=X_train.shape[1],
                                f_attivazione_output=config.get('TRAINING', 'f_attivazione_output_cla'),
                                loss=config.get('TRAINING', 'loss_senza_tuning_cla'),
                                ottimizzatore=config.get('TRAINING', 'ottimiz_senza_tuning_cla'),
                                lr=float(config.get('TRAINING', 'lr_senza_tuning_cla')),
                                ki=None,
                                nodi_Dense=ast.literal_eval(config.get('TRAINING', 'nodi_Dense_cla')),
                                coeff_Dense=ast.literal_eval(config.get('TRAINING', 'coeff_Dense_cla')),
                                coeff_Dropout=ast.literal_eval(config.get('TRAINING', 'coeff_Dropout_cla')),
                                trainable=True,
                                initial_bias=initial_bias)
        
        history, modello = f_fit_modello(modello, X_train, X_val, np.float32(y_train), np.float32(y_val), lista_callbacks, param_fit)
        predict = f_ricalibrazione_Caplin(b1, f_predict_modello(modello, X_train_val), cartella_beta1_tuning_combo)
    
        df_tuning_beta_1.loc[b1, 'auc'] = average_precision_score(df_osservato.values.squeeze(), predict)
    
        modello.save(f'{cartella_beta1_tuning_combo}/modello_cla.keras')
        pd.DataFrame(history.history).to_csv(f'{cartella_beta1_tuning_combo}/history_cla.csv')
        pickle.dump(scaler, open(f'{cartella_beta1_tuning_combo}/scaler_cla.pkl', 'wb'))
    
    print('\nFINE DEL CICLO DI TUNING SU BETA_1. SELEZIONO IL MODELLO MIGLIORE\n')
    beta1_migliore = df_tuning_beta_1['auc'].idxmax()
    combo_beta1_migliore = list(df_tuning_beta_1.index).index(beta1_migliore)
    
    modello_cla = load_model(f'{cartella_tuning_Caplin}/combo_{combo_beta1_migliore}/modello_cla.keras', custom_objects={'SOL_': SOL, 'dice_loss': f_modello_rete}) # ??? Non da problemi ma non sono certo si faccia così
    scaler_cla = pickle.load(open(f'{cartella_tuning_Caplin}/combo_{combo_beta1_migliore}/scaler_cla.pkl', 'rb'))
    beta_1 = copy.deepcopy(beta1_migliore) # pd.read_csv(f'{cartella_tuning_Caplin}/combo_{combo_beta1_migliore}/df_beta_1.csv', index_col=0).loc[0, 'beta_1']
    df_tuning_beta_1.to_csv(f'{cartella_output_training_k}/df_tuning_beta_1.csv', index=True, header=True, mode='w')
    print(f"\ndf_tuning_beta_1:\n{tabulate(df_tuning_beta_1, tablefmt='simple', headers='keys')}\n")
    
    os.system(f'mv {cartella_tuning_Caplin}/combo_{combo_beta1_migliore}/* {cartella_output_training_k}/.')
    os.system(f'rm -rf {cartella_tuning_Caplin}')
    
    return modello_cla, scaler_cla, beta_1

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_SMOTE(df_X, df_y, config):
    """Procedura SMOTE."""
    print(f"\n'usa_SMOTE_cla' = {config.getboolean('TRAINING', 'usa_SMOTE_cla')}")
    print(f"\n'tipo_di_SMOTE_cla' = {config.get('TRAINING', 'tipo_di_SMOTE_cla')}\n")
    # df_X['indici'] = np.arange(0, len(df_X))
    print(f'Lunghezza originaria: {len(df_y)}, conteggio originario: {Counter(df_y)}')
    lunghezza_originaria = len(df_y)
    
    dict_param_SMOTE = {'sampling_strategy': 'minority', 'random_state': int(config.get('COMMON', 'seed'))}

    if config.get('TRAINING', 'tipo_di_SMOTE_cla') == 'SMOTE':
        istanza_smote = imblearn.over_sampling.SMOTE(k_neighbors=5, **dict_param_SMOTE)
        
    elif config.get('TRAINING', 'tipo_di_SMOTE_cla') == 'BorderlineSMOTE':
        istanza_smote = imblearn.over_sampling.BorderlineSMOTE(k_neighbors=5, **dict_param_SMOTE)
        
    elif config.get('TRAINING', 'tipo_di_SMOTE_cla') == 'SVMSMOTE':
        istanza_smote = imblearn.over_sampling.SVMSMOTE(k_neighbors=5, **dict_param_SMOTE)
        
    elif config.get('TRAINING', 'tipo_di_SMOTE_cla') == 'KMeansSMOTE':
        istanza_smote = imblearn.over_sampling.KMeansSMOTE(k_neighbors=5, **dict_param_SMOTE)

    elif config.get('TRAINING', 'tipo_di_SMOTE_cla') == 'AdaptiveSyntheticSampling':
        istanza_smote = imblearn.over_sampling.ADASYN(n_neighbors=5, **dict_param_SMOTE)
        
    df_X, df_y = istanza_smote.fit_resample(df_X, df_y)
    # df_indici_train_cla = df_X.pop('indici')
    # Il primo blocco di indici è in ordine, il secondo è disordinato, quindi quelli nuovi li concatena. Devo mischiarli.
    df_X = pd.concat([df_X, df_y], axis=1)
    df_X = shuffle(df_X, random_state=int(config.get('COMMON', 'seed')))

    # Faccio in modo che il numero di sample rimanga quello originario. Avrò un dataset molto vicino ad essere perfettamente bilanciato.
    df_X = df_X.sample(n=lunghezza_originaria, replace=False, random_state=int(config.get('COMMON', 'seed')))
    df_y = df_X.pop(config.get('COMMON', 'colonna_variabile_da_prevedere'))
        
    print(f'Lunghezza finale: {len(df_y)}, conteggio finale: {Counter(df_y)}')
    assert lunghezza_originaria == len(df_y)
    
    return df_X, df_y

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def costruzione_dataset_singolo_modello(s, m, forecast_lead_time, percorso_file, df_coordinate, config, usa_pioggia_modelli, percorso_pioggia, variabili_suolo, variabili_quota, livelli):
    ### Obsoleta da quando ho cambiato modo di estrarre i punti
    """Funzione per costruire il dataset singolo nel preprocessing."""
    df_originale = pd.read_csv(percorso_file, index_col=0, parse_dates=True, compression='gzip').astype(int)
    lista_osservati = df_coordinate.loc[s].iloc[-4:]
    
    # print('\nCONTROLLO CHE EFFETTIVAMENTE CI SONO GLI OSSERVATI CHE CI DOVREBBERO ESSERE E NON CI SONO QUELLI CHE NON CI DOVREBBERO ESSERE\n')
    
    for l in lista_osservati.index:
        assert (l in df_originale.columns) == lista_osservati.loc[l]
    
    del (l)
    
    variabili_quota = [f'{x}{y}' for x in variabili_quota for y in livelli] # {x} ha già alla fine un underscore
    
    df_feature_quota = df_originale[[x for x in df_originale.columns if x.rsplit('_', 2)[0] in variabili_quota]]
    df_feature_suolo = df_originale[[x for x in df_originale.columns if f"{x.split('_')[0]}_" in variabili_suolo]]

    if usa_pioggia_modelli:
        df_pioggia = pd.read_csv(f'{percorso_pioggia}/df_{forecast_lead_time}_{s}.csv', index_col=0, parse_dates=True)
        df_pioggia = df_pioggia.replace({np.nan: -9999})
        df_pioggia = df_pioggia * 100
        df_pioggia.columns = [f'pioggia_{x}_{s}' for x in df_pioggia.columns]
        
        df = pd.concat([df_feature_suolo, df_feature_quota, df_pioggia], axis=1)
        
    else:
        df = pd.concat([df_feature_suolo, df_feature_quota], axis=1)
        
    df.columns = [f'{x}_{m}' for x in df.columns]
    
    return df

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_modello_rete(shape, f_attivazione_output, loss, ottimizzatore, lr, ki, trainable, nodi_Dense, coeff_Dense, coeff_Dropout, initial_bias=None):
    """Creo il modello di classificazione/regressione."""
    assert len(nodi_Dense) == 2
    assert len(coeff_Dense) >= 2
    assert len(coeff_Dropout) >= 2
    assert len(coeff_Dense) == len(coeff_Dropout)
    
    # ===
    # ======
    # ========= SCHELETRO DELLA RETE
    
    # -------------
    x_in = Input((shape,))
    x = Dropout(coeff_Dropout[0])(x_in)
    x1 = Dense(int(shape * coeff_Dense[0]), activation='relu', kernel_regularizer='l2', kernel_initializer=ki, trainable=trainable)(x)
    x = Dropout(coeff_Dropout[1])(x1)
    x = Dense(int(shape * coeff_Dense[1]), activation='relu', kernel_initializer=ki, trainable=trainable)(x)
    x = Dropout(coeff_Dropout[2])(x)
    x = Dense(int(shape * coeff_Dense[2]), activation='relu', kernel_initializer=ki, trainable=trainable)(x)
    x = Dropout(coeff_Dropout[3])(x)
    x2 = Dense(int(shape * coeff_Dense[3]), activation='relu', kernel_initializer=ki, trainable=trainable)(x)
    # -------------
    # ------------- Funziona ma non è ottimizzata per len(coeff_Dropout) == len(coeff_Dense) == 2
    # x_in = Input((shape,))
    # x = Dropout(coeff_Dropout[0])(x_in)
    # x1 = Dense(int(shape * coeff_Dense[0]), activation='relu', kernel_regularizer='l2', kernel_initializer=ki, trainable=trainable)(x)
    # x = Dropout(coeff_Dropout[1])(x1)

    # for i, j in zip(coeff_Dense[1:], coeff_Dropout[2:]):
    #     print(i,j)
    #     x = Dense(int(shape * i), activation='relu', kernel_initializer=ki, trainable=trainable)(x)
    #     x = Dropout(j)(x)
            
    # x2 = Dense(int(shape * coeff_Dense[-1]), activation='relu', kernel_initializer=ki, trainable=trainable)(x)
    # -------------

    xadd = Add()([x1, x2])
    xadd = PReLU(trainable=trainable)(xadd)
    x = Dense(nodi_Dense[0], activation='swish', kernel_regularizer='l2', kernel_initializer=ki)(xadd)
    x = Dense(nodi_Dense[1], activation='LeakyReLU', kernel_regularizer='l2', kernel_initializer=ki)(x)
    out = Dense(1, activation=f_attivazione_output, bias_initializer=initial_bias, kernel_regularizer='l2')(x)
    modello = Model(x_in, out)
    
    # =========
    # ======
    # ===
    
    # ===
    # ======
    # ========= SCELTA DELLA LOSS

    if loss == 'binary_crossentropy':
        loss = BinaryCrossentropy()

    if loss == 'huber':
        loss = Huber(delta=1.0)

    if loss == 'hinge':
        loss = Hinge()

    if loss == 'focal_crossentropy':
        loss = BinaryFocalCrossentropy(apply_class_balancing=False)

    if loss == 'mse':
        loss = MeanSquaredError()

    if loss == 'mae':
        loss = MeanAbsoluteError()
        
    if loss == 'tss':
        loss = SOL(score='tss', distribution='uniform', mu=0.5, delta=0.1)

    if loss == 'dice':
        # loss = tf.keras.losses.Dice() # Tensorflow 2.13 non l'ha
        
        def dice_loss(y_true, y_pred):
            numerator = 2 * tf.reduce_sum(y_true * y_pred)
            denominator = tf.reduce_sum(y_true + y_pred)
            return 1 - numerator / (denominator + epsilon())
    
        loss = dice_loss
        
    if loss == 'auc':
        # Vedi https://www.kaggle.com/code/michaelbryantds/auc-custom-loss-function-top-4
        
        def WMWStatistic(gamma=0.4, p=2):
            """Compute a loss function based on the approximation of the normalized Wilcoxon-Mann-Whitney (WMW) statistic.
            
            The normalized WMW statistic can be shown to be equivalent to the area under
            the ROC curve. However, the statistic is a step function so it is not
            differentiable. The normalized WCW statistic can be approximated with a smooth,
            differentiable function which makes the approximated version an ideal loss
            function for optimizing for the AUC-ROC metric.
            
            The loss function has two parameters, gamma and p, which are recommended
            to be kept between 0.1 to 0.7 and at 2 or 3, respectively.
            
            For more information:
            Optimizing Classifier Performance via an Approximation to the
            Wilcoxon-Mann-Whitney Statistic. Yan, Lian and Dodier, Robert H. and Mozer,
            Michael and Wolniewicz, Richard H. International Conference on Machine
            Learning (2003).
            """
            def loss(y_true, y_pred):
        
                # Convert labels and predictions to float64.
                y_true = tf.cast(y_true, dtype="float64")
                y_pred = tf.cast(y_pred, dtype="float64")
        
                # Boolean vector for determining positive and negative labels.
                boolean_vector = tf.greater_equal(y_true, 0.5)
        
                # Mask predictions to seperate true positive and negatives.
                positive_predictions = tf.boolean_mask(y_pred, boolean_vector)
                negative_predictions = tf.boolean_mask(y_pred, ~boolean_vector)
        
                # Obtain size of new arrays.
                m = tf.reduce_sum(tf.cast(boolean_vector, dtype="float64"))
                n = tf.reduce_sum(tf.cast(~boolean_vector, dtype="float64"))
        
                # Reshape arrays into original shape.
                positive_predictions = tf.reshape(positive_predictions, shape=(m, 1))
                negative_predictions = tf.reshape(negative_predictions, shape=(n, 1))
        
                # Convert gamma parameter to float64.
                gamma_array = tf.constant(gamma, dtype="float64")
        
                # Broadcast gamma parameter to MxN matrix.
                gamma_array = tf.broadcast_to(gamma_array, shape=(m, n))
        
                # Broadcast positive predictions to MxN.
                positive_predictions = tf.broadcast_to(positive_predictions, shape=(m, n))
        
                # Broadcast negative predictions to NxM then transpose.
                negative_predictions = tf.transpose(tf.broadcast_to(negative_predictions, shape=(n, m)))
            
                # Subtract positive predictions matrix from negative predictions matrix.
                sub_neg_pos = tf.subtract(negative_predictions, positive_predictions)
        
                # Add gamma matrix to subtracted negative/positive matrix.
                add_gamma = tf.add(sub_neg_pos, gamma_array)
        
                # Check if positive predictions are less than negative predictions plus
                # gamma.
                inequality_check = tf.math.less(tf.subtract(positive_predictions,
                                                            negative_predictions), gamma)
        
                # Convert Boolean values to float64.
                inequality_check = tf.cast(inequality_check, dtype="float64")
        
                # Element-wise multiplication which effectively masks values that do not
                # meet inequality criterion.
                inequality_mask = tf.math.multiply(inequality_check, add_gamma)
        
                # Element-wise raise to power P.
                raise_to_p = tf.math.pow(inequality_mask, p)
        
                # Sum all elements.
                return tf.reduce_sum(raise_to_p)
        
            return loss

        loss = WMWStatistic(gamma=0.02, p=2)
        
    # =========
    # ======
    # ===
    
    # ===
    # ======
    # ========= SCELTA DELL'OTTIMIZZATORE
        
    if ottimizzatore == 'adam':
        opt = tf.keras.optimizers.Adam(lr)

    if ottimizzatore == 'RMSprop':
        opt = tf.keras.optimizers.RMSprop(lr)

    if ottimizzatore == 'sgd':
        opt = tf.keras.optimizers.SGD(lr)

    # =========
    # ======
    # ===
    
    # ===
    # ======
    # ========= SCELTA DELLE METRICHE DA MONITORARE PER IL CLASSIFICATORE
    
    dict_metriche_compile = {}
    if f_attivazione_output == 'sigmoid':
        dict_metriche_compile['metrics'] = ['accuracy',
                                            # SOL(score='tss', distribution='uniform', mu=0.5, delta=0.1),
                                            # tf.keras.metrics.F1Score(average=None), # Rimane costante, anche se cambio 'average'
                                            tf.keras.metrics.Precision(name='precision'),
                                            tf.keras.metrics.Recall(name='recall'),
                                            tf.keras.metrics.AUC(curve='PR', name='auc')]
        
        # if loss == 'tss':
        #     dict_compile['run_eagerly'] = True
        # # # Era specificato da Sabrina nella mail su UniGe del 09/11/23
        # # # Maggiori dettagli qui https://discuss.tensorflow.org/t/what-does-the-run-eagerly-parameter-in-model-compile-do/1924
        
    # =========
    # ======
    # ===
    
    # ===
    # ======
    # ========= COMPILAZIONE DEL MODELLO
    
    modello.compile(loss=loss, optimizer=opt, **dict_metriche_compile)
    
    return modello

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_learning_rate_customizzato(cartella_output, config, cla_reg=None):
    """Funzione per il learning rate variabile."""
    quale_funzione = config.get('TRAINING', f'dec_LR_tipo_di_funzione_{cla_reg}')
    lr_iniziale = float(config.get('TRAINING', f'dec_LR_lr_iniziale_{cla_reg}'))
    lr_min = float(config.get('TRAINING', f'dec_LR_lr_minimo_{cla_reg}'))
    max_num_epoche = int(config.get('TRAINING', f'epoche_senza_tuning_{cla_reg}'))
    n_epoche_al_minimo = int(max_num_epoche * 0.3)
    
    def f_decrescita_esp_LR(epoch):
        # https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/LearningRateScheduler
        # https://www.semanticscholar.org/paper/Exponential-decay-sine-wave-learning-rate-for-fast-An-Wang/7c8c94ee1041fc0e49901ab7671239f7c5c1b6be
        # https://math.stackexchange.com/questions/2885002/function-for-sine-wave-between-two-exponential-cuves
        # https://towardsdatascience.com/learning-rate-schedules-and-adaptive-learning-rate-methods-for-deep-learning-2c8f433990d1
        
        # import matplotlib.pyplot as plt
        # epoch = np.arange(1, 100)
        # lr = lr_iniziale * math.e ** (-epoch * 0.1)
        # plt.plot(epoch, lr)
        # plt.show()
        # plt.close()
        
        if quale_funzione == 'lineare':
            lr = lr_iniziale + (lr_min - lr_iniziale) / (max_num_epoche - n_epoche_al_minimo) * epoch
            lr = np.clip(lr, a_min=lr_min, a_max=lr_iniziale)

        elif quale_funzione == 'esponenziale':
            lr = lr_iniziale * ((lr_min / lr_iniziale) ** (1 / (max_num_epoche - n_epoche_al_minimo))) ** epoch
            lr = np.clip(lr, a_min=lr_min, a_max=lr_iniziale)
        
        elif quale_funzione == 'esponenziale_sinusoidale':
            alpha = 0.05
            beta = 0.2
            T = 4
            b = 0.1
            esp = math.e
            fattore_per_corr_il_massimo = 0.36
            # per anticipare il minimo diminuisci T o aumenta alpha
            
            lr = lr_iniziale * fattore_per_corr_il_massimo * esp ** (-alpha * epoch / T) * (np.sin(beta * (epoch / (b * 2 * math.pi))) + esp ** (-alpha * epoch / T) + 1)
            lr = np.clip(lr, a_min=lr_min, a_max=lr_iniziale)
            
        if not os.path.exists(f'{cartella_output}/funzione_learning_rate_{cla_reg}.png'):
            plotta_learning_rate_customizzato(cla_reg, cartella_output, quale_funzione, lr_iniziale, lr_min, max_num_epoche, n_epoche_al_minimo)
        
        return lr
    
    return f_decrescita_esp_LR

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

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

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_usa_LearningRateScheduler(X_train, X_val, y_train, y_val, cartella_output, cla_reg=None, config=None, andamento_lr='lineare', init_bias=None, pesi=None, modello_cla=None):
    """Funzione per trovare il learning rate ottimale."""
    # https://dev.mrdbourke.com/tensorflow-deep-learning/02_neural_network_classification_in_tensorflow/#finding-the-best-learning-rate
    # https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/LearningRateScheduler
    # https://datascience.stackexchange.com/questions/63223/learning-rate-scheduler
    print(f"\n'usa_LearningRateScheduler_cla' = {config.getboolean('TRAINING', 'usa_LearningRateScheduler_cla')}\n")
    # andamento_lr -> esponenziale o lineare
    lr_inizio = 1e-6
    lr_fine = 1e-2
    cosa_guardo = 'loss' # loss, auc oppure una delle history_lr.history.keys()
    
    if cla_reg == 'cla':
        trainable = True
    else:
        trainable = config.getboolean('TRAINING', 'train_del_core_del_reg')
    
    modello_lr = f_modello_rete(shape=X_train.shape[1],
                              f_attivazione_output=config.get('TRAINING', f'f_attivazione_output_{cla_reg}'),
                              loss=config.get('TRAINING', f'loss_senza_tuning_{cla_reg}'),
                              ottimizzatore=config.get('TRAINING', f'ottimiz_senza_tuning_{cla_reg}'),
                              lr=float(config.get('TRAINING', f'lr_senza_tuning_{cla_reg}')),
                              ki=None,
                              nodi_Dense=ast.literal_eval(config.get('TRAINING', f'nodi_Dense_{cla_reg}')),
                              coeff_Dense=ast.literal_eval(config.get('TRAINING', f'coeff_Dense_{cla_reg}')),
                              coeff_Dropout=ast.literal_eval(config.get('TRAINING', f'coeff_Dropout_{cla_reg}')),
                              trainable=trainable,
                              initial_bias=init_bias,
                              valore_bias_init_reg=float(config.get('TRAINING', 'valore_bias_init_reg')),
                              dove_bias_init_reg=config.get('TRAINING', 'dove_bias_init_reg'))
    
    if cla_reg == 'reg':
        modello_lr.set_weights(modello_cla.get_weights())
        
        ultimo_layer_reg = modello_lr.layers[-1]
        if (
                hasattr(ultimo_layer_reg, 'bias') and
                config.get('TRAINING', 'dove_bias_init_reg') == 'bias' and
                ultimo_layer_reg.bias is not None and
                init_bias is not None
            ):
            
            ultimo_layer_reg.bias.assign(tf_constant(float(config.get('TRAINING', 'valore_bias_init_reg'))), shape=ultimo_layer_reg.bias.shape, dtype=ultimo_layer_reg.bias.dtype)
    
    param_fit_lr = {'verbose': 0,
                    'shuffle': True,
                    'batch_size': int(config.get('TRAINING', f'batch_size_senza_tuning_{cla_reg}')),
                    'epochs': 50}
    
    if cla_reg == 'cla':
        param_fit_lr[config.get('TRAINING', 'modo_peso_classi_cla')] = pesi
    else:
        param_fit_lr['sample_weight'] = pesi
    
    if andamento_lr == 'esponenziale':
        a_esp = lr_inizio
        b_esp = (lr_fine / lr_inizio) ** (1 / param_fit_lr['epochs'])
        callbacks_LearningRateScheduler = LearningRateScheduler(lambda epoch: a_esp * b_esp ** epoch) # esponenziale (risolvi y=a*b^x ???)
    elif andamento_lr == 'lineare':
        callbacks_LearningRateScheduler = LearningRateScheduler(lambda epoch: lr_inizio + epoch * (lr_fine - lr_inizio) / param_fit_lr['epochs']) # lineare (risolvi y=a+b*x)

    history_lr, _ = f_fit_modello(modello_lr, X_train, X_val, np.float32(y_train), np.float32(y_val), callbacks_LearningRateScheduler, param_fit_lr)
    pd.DataFrame(history_lr.history).to_csv(f'{cartella_output}/history_LearningRateScheduler_{cla_reg}.csv')
    
    ind_max_slope = np.argmax(np.array(history_lr.history[cosa_guardo][:-1]) - np.array(history_lr.history[cosa_guardo][1:]))
    
    lr_ottimale = history_lr.history['lr'][ind_max_slope]
    
    plt.semilogx(history_lr.history['lr'], history_lr.history[cosa_guardo], marker='.')
    plt.scatter(lr_ottimale, history_lr.history[cosa_guardo][ind_max_slope], c='tab:red', marker='o', zorder=2)
    plt.xlabel('Learning Rate')
    plt.ylabel(cosa_guardo)
    plt.title(f'Learning rate vs. {cosa_guardo}')
    plt.text(lr_inizio, min(history_lr.history[cosa_guardo]), f"lr ottimale = {lr_ottimale:.2e}")
    plt.savefig(f'{cartella_output}/plot_LearningRateScheduler_{cla_reg}.png', dpi=300, format='png', bbox_inches='tight')
    plt.close()

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_seleziono_regressore_migliore(modo, dict_risultati_tunining, cartella):
    """Seleziono il modello di regressione migliore sulla base di una metrica."""
    # Come tratto gli errori in df_errori_train_val_reg?
    #     1. rmse * mae * (1-abs(pearson))
    #     2. nrmse * nmae * (1-abs(pearson))
    #     3. nrmse * nmae
    
    df_indici_modello_migliore = pd.DataFrame(np.nan, index=dict_risultati_tunining.keys(), columns=['indice_modello_migliore'])
    
    for n, risultato in dict_risultati_tunining.items():
        r = risultato['df_errori_train_val_reg']

        if modo == 'rmse * mae * (1-abs(pearson))':
            indice_modello_migliore = r.loc['rmse'][0] * r.loc['mae'][0] * (1 - abs(r.loc['pearson'][0]))

        elif modo == 'nrmse * nmae * (1-abs(pearson))':
            indice_modello_migliore = r.loc['nrmse'][0] * r.loc['nmae'][0] * (1 - abs(r.loc['pearson'][0]))

        elif modo == 'nrmse * nmae':
            indice_modello_migliore = r.loc['nrmse'][0] * r.loc['nmae'][0]
            
        df_indici_modello_migliore.loc[n, 'indice_modello_migliore'] = indice_modello_migliore

    df_indici_modello_migliore = df_indici_modello_migliore.sort_values('indice_modello_migliore', ascending=True) # Devo prendere il più piccolo, non il più grande
    n_combo_tuning_migliore = df_indici_modello_migliore.index[0]

    # print('\nMODELLO DI REGRESSIONE MIGLIORE\n')
    modello = load_model(f'{cartella}/tuning_reg/combo_{n_combo_tuning_migliore}/modello_reg.keras')
    
    os.system(f'cp {cartella}/tuning_reg/combo_{n_combo_tuning_migliore}/* {cartella}/.')
    df_indici_modello_migliore.to_csv(f'{cartella}/tuning_reg/df_indici_modello_migliore.csv', index=True, header=True, mode='w', na_rep=np.nan)
    pickle.dump(dict_risultati_tunining, open(f'{cartella}/tuning_reg/dict_risultati_tunining.pkl', 'wb'))

    os.system(f'rm -rf {cartella}/tuning_reg/combo_*') # Tolgo i tuning perché altrimenti lo spazio disco esplode
    
    return modello

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def prendi_4_indici(lat, lon, df_lat, df_lon):
    """Ritorna i 4 indici di coordinate più vicine ad un dato punto lat,lon.

    Parameters
    ----------
    lat : float
        latitudine della stazione.
    lon : float
        longitudine della stazione.
    df_lat : Dataframe
        Dataframe meshgrid contenente la griglia in latitudine.
    df_lon : TYPE
        Dataframe meshgrid contenente la griglia in longitudine.

    Returns
    -------
    ind_A : tuple
        Tuple di due numpy.ndarray contenenti gli indici del punto A.
    ind_B : tuple
        Tuple di due numpy.ndarray contenenti gli indici del punto B.
    ind_C : tuple
        Tuple di due numpy.ndarray contenenti gli indici del punto C.
    ind_D : tuple
        Tuple di due numpy.ndarray contenenti gli indici del punto D.

    """
    d = (np.abs(df_lon.values - lon) + np.abs(df_lat.values - lat)) # distanze
    
    ind_A    = np.where(d == np.min(d))
    d[ind_A] = 9999
    ind_B    = np.where(d == np.min(d))
    d[ind_B] = 9999
    ind_C    = np.where(d == np.min(d))
    d[ind_C] = 9999
    ind_D    = np.where(d == np.min(d))
    
    return ind_A, ind_B, ind_C, ind_D

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_errori_classificazione(osservato, previsto, nome_df=None):
    """Funzione per gli errori di classificazione."""
    df = pd.DataFrame(columns=[nome_df])
    
    previsto = np.array(previsto).squeeze()
    osservato = np.array(osservato).squeeze()
    
    df_report = pd.DataFrame.from_dict(classification_report(osservato, previsto, zero_division=1, output_dict=True, labels=[0, 1]), orient='columns').rename(columns={'0.0': '0', '1.0': '1'})
    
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
    df.loc['hss'] = 2 * (tp * tn - fp * fn) / (df.loc['num_positive'][0] * df.loc['num_pred_neg'][0] + df.loc['num_pred_pos'][0] * df.loc['num_negative'][0])
    df.loc['csi'] = tp / (tp + fp + fn)
    
    df.loc['tnr'] = tn / df.loc['num_negative'][0]
    df.loc['fpr'] = fp / df.loc['num_negative'][0]
    df.loc['fnr'] = fn / df.loc['num_positive'][0]
    df.loc['tpr'] = tp / df.loc['num_positive'][0]
    
    df.loc['tot_population'] = df.loc['num_positive'][0] + df.loc['num_negative'][0]
    df.loc['accuracy'] = df_report['accuracy'][0] * 100
    df.loc['balanced_accuracy'] = (df.loc['tpr'][0] + df.loc['tnr'][0] / 2) * 100
    
    df.loc['prevalence[1]'] = df.loc['num_positive'][0] / df.loc['tot_population'][0]
    df.loc['prevalence[0]'] = df.loc['num_negative'][0] / df.loc['tot_population'][0]
    # df.loc['prevalence[1]'] = Counter(osservato)[1] / df.loc['tot_population'][0]
    # df.loc['prevalence[0]'] = Counter(osservato)[0] / df.loc['tot_population'][0]
    
    df.loc['precision[0]'] = df_report.loc['precision', '0']
    df.loc['recall[0]'] = df_report.loc['recall', '0']
    df.loc['f1-score[0]'] = df_report.loc['f1-score', '0']
    df.loc['precision[1]'] = df_report.loc['precision', '1']
    df.loc['recall[1]'] = df_report.loc['recall', '1']
    df.loc['f1-score[1]'] = df_report.loc['f1-score', '1']
    
    # df.loc['npv'] = tn / df.loc['num_pred_neg'][0]
    # df.loc['fdr'] = fp / df.loc['num_pred_pos'][0]
    # df.loc['for'] = fn / df.loc['num_pred_neg'][0]
    # df.loc['ppv'] = tp / df.loc['num_pred_pos'][0]
    
    # df.loc['markedness'] = df.loc['ppv'][0] + df.loc['npv'][0] - 1
    # df.loc['fowlkes_mallows'] = np.sqrt(df.loc['ppv'][0] * df.loc['tpr'][0])
    # df.loc['matthews_corr'] = np.sqrt(df.loc['tpr'][0] * df.loc['tnr'][0] * df.loc['ppv'][0] * df.loc['npv'][0]) - np.sqrt(df.loc['fnr'][0] * df.loc['fpr'][0] * df.loc['for'][0] * df.loc['fdr'][0])
    
    # df.loc['informedness'] = df.loc['tpr'][0] + df.loc['tnr'][0] - 1
    # df.loc['prevalence_threshold'] = (np.sqrt(df.loc['tpr'][0] * df.loc['fpr'][0]) - df.loc['tpr'][0]) / (df.loc['tpr'][0] - df.loc['fpr'][0])
    # df.loc['lr+'] = df.loc['tpr'][0] / df.loc['fpr'][0]
    # df.loc['lr-'] = df.loc['fnr'][0] / df.loc['tnr'][0]
    # df.loc['dor'] = df.loc['lr+'][0] / df.loc['lr-'][0]
    
    return df

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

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
    df.loc['nrmse']   = 100 * (np.sqrt(np.sum(errore ** 2) / np.sum(osservato**2)))
    
    if previsto.size == 0 or previsto.size == 1:
        # Se è 0 vuol dire che, ad esempio, non ci sono TP
        df.loc['pearson'] = 0
    else:
        df.loc['pearson'] = np.sum((previsto - np.mean(previsto)) * (osservato - np.mean(osservato))) / np.sqrt(np.sum((previsto - np.mean(previsto)) ** 2) * np.sum((osservato - np.mean(osservato)) ** 2))
    
    if np.isnan(df.loc['pearson'][0]):
        # raise Exception('In questo caso non so cosa fare... una delle due serie dovrebbe essere costante.')
        # O l'osservato o la previsione sono costanti.
        # Metto 0 per proseguire.
        df.loc['pearson'] = 0

    return df

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_errori_regressione_train_val(df_osservato_reg_orig, df_indici_train_reg, df_indici_val_reg, df_osservato_reg, predict_reg_train, predict_reg_val, predict_reg_train_val):
    """Funzione per calcolare gli errori di regressione sul training, validation e training+validation."""
    print('\nERRORI DEL REGRESSORE SUI DATASET DI TRAINING + VALIDATION\n')
    
    '''
    Come nello script plot.py, qui bisogna fare attenzione.
        1. Calcolo gli errori direttamente; in altre parole lo faccio rispetto al modo
           in cui ho selezionato i dati per addestrare il regressore.
        
        Non mi pare ci siano altri modi...
        
    '''

    df_errori_train_reg = f_errori_regressione(df_osservato_reg_orig.iloc[df_indici_train_reg.values], predict_reg_train, nome_df='df_errori_train_reg')
    print(f"\n{tabulate(df_errori_train_reg, tablefmt='simple', headers='keys')}")

    df_errori_val_reg = f_errori_regressione(df_osservato_reg_orig.iloc[df_indici_val_reg.values], predict_reg_val, nome_df='df_errori_val_reg')
    print(f"\n{tabulate(df_errori_val_reg, tablefmt='simple', headers='keys')}")

    df_errori_train_val_reg = f_errori_regressione(df_osservato_reg, predict_reg_train_val, nome_df='df_errori_train_val_reg')
    print(f"\n{tabulate(df_errori_train_val_reg, tablefmt='simple', headers='keys')}")
    
    return df_errori_train_val_reg

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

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
        ss = (indice_previsto - indice_benchmark)/(indice_ottimale - indice_benchmark)
    except ZeroDivisionError:
        ss = 0
    
    if not mirror:
        return ss * 100
    
    else:
        if ss > 0:
            return ss * 100
        
        else:
            ss = -(indice_benchmark - indice_previsto)/(indice_ottimale - indice_previsto)
            return ss * 100

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_errori_classificazione_regressione(osservato, previsto, cla_reg, nome_df=None):
    """Funzione per la scelta automatica di errori di regressione o classificazione."""
    if cla_reg == 'cla':
        return f_errori_classificazione(osservato, previsto, nome_df)
    elif cla_reg == 'reg':
        return f_errori_regressione(osservato, previsto, nome_df)
    
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_bootstrap(X, y, indici=False, numero_bootstrap=1, seed_iniziale=777):
    """Genera un dizionario di dataset X e y coerenti bootstrappati."""
    # Usando un dataset sintetico ho verificato che i due metodi danno gli stessi risultati, a parità di seed.
    # I dataset X e y che ho usato erano:
    # import string
    
    # X = np.array([list([x] * 3) for x in string.ascii_lowercase])
    # y = np.array([x for x in string.ascii_uppercase])
    # gli indici possono essere: indici = np.arange(X.shape[0]) oppure indici = np.arange(100, X.shape[0] + 100)
    
    # Per vedere le lettere allineate, vedile unite con:
    # Z_IB = np.hstack((X_IB, y_IB.reshape(X_IB.shape[0], 1)))
    # Z_OOB = np.hstack((X_OOB, y_OOB.reshape(X_OOB.shape[0], 1)))
    
    assert numero_bootstrap >= 1
    
    dict_bootstrap = {x: {'X_IB': None,
                             'y_IB': None,
                             'X_OOB': None,
                             'y_OOB': None,
                             'indici_IB': None,
                             'indici_OOB': None} for x in range(numero_bootstrap)}

    for i in range(numero_bootstrap):
        
        ### >>> METODO 1 <<<
        ### Baco del metodo 1: Se X e y (e anche indici) non sono dei ndarray, non riesce a trovare i corrispettivi IB e OOB perché con pandas
        ### non capisco bene come fare. Non so bene come risolvere questa cosa e visto che uso pandas uso il metodo due che non ha questo
        ### difetto. Rimane però verissimo che se uso ndarray per creare i dataset IB e OOB i due metodi sono identici.
        # if not type(indici) == bool:
        #     X_IB, y_IB, indici_IB = resample(X, y, indici, replace=True, random_state=seed_iniziale + i)
        #     X_OOB, y_OOB = np.array([x for x in X if x not in X_IB]), np.array([x for x in y if x not in y_IB])
        #     indici_OOB = np.array([x for x in indici if x not in indici_IB])
            
        # else:
        #     X_IB, y_IB   = resample(X, y, replace=True, random_state=seed_iniziale + i)
        #     X_OOB, y_OOB = np.array([x for x in X if x not in X_IB]), np.array([x for x in y if x not in y_IB])
        #     indici_IB = None
        #     indici_OOB = None

        # dict_bootstrap[i]['X_IB'] = X_IB
        # dict_bootstrap[i]['y_IB'] = y_IB

        # dict_bootstrap[i]['X_OOB'] = X_OOB
        # dict_bootstrap[i]['y_OOB'] = y_OOB

        # dict_bootstrap[i]['indici_IB']  = indici_IB
        # dict_bootstrap[i]['indici_OOB'] = indici_OOB

        ### >>> METODO 2 <<<
        campionati     = _generate_sample_indices(seed_iniziale + i, len(X), len(X))
        non_campionati = _generate_unsampled_indices(seed_iniziale + i, len(X), len(X))

        if type(X) == pd.core.frame.DataFrame:
            dict_bootstrap[i]['X_IB'] = X.iloc[campionati]
            dict_bootstrap[i]['y_IB'] = y.iloc[campionati]

        else:
            dict_bootstrap[i]['X_IB'] = X[campionati]
            dict_bootstrap[i]['y_IB'] = y[campionati]

        if type(y) == pd.core.frame.Series:
            dict_bootstrap[i]['X_OOB'] = X.iloc[non_campionati]
            dict_bootstrap[i]['y_OOB'] = y.iloc[non_campionati]
        
        else:
            dict_bootstrap[i]['X_OOB'] = X[non_campionati]
            dict_bootstrap[i]['y_OOB'] = y[non_campionati]
                
        if not type(indici) == bool:
            if type(indici) == pd.core.frame.DataFrame:
                dict_bootstrap[i]['indici_IB'] = indici.iloc[campionati]
                dict_bootstrap[i]['indici_OOB'] = indici.iloc[non_campionati]
            else:
                dict_bootstrap[i]['indici_IB'] = indici[campionati]
                dict_bootstrap[i]['indici_OOB'] = indici[non_campionati]
                
    return dict_bootstrap

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

def f_predict_stazione(cartella_dati, predict_di_ensemble, s, k, df_feature_stazione, df_indici_stazione, config_training,
                       modello_cla, modello_reg, scaler_cla, scaler_reg, cartella_dati_modelli_trainati, cumulata_da_prevedere):
    """Funzione per fare il predict completo di una stazione di test."""
    df_feature_stazione.columns = [x.replace(f'_{s}', '') for x in df_feature_stazione.columns]
    
    ### ESTRAGGO GLI OSSERVATI ELIMINANDOLI DAL DATAFRAME DELLE FEATURE
    df_osservato_reg, df_osservato_cla = f_creazione_df_osservati(df_feature_stazione, config_training)
    assert df_osservato_reg.max() != 0 and df_osservato_cla.max() == 1
    
    ### ORDINO LE PREVISIONI IN DEI DATAFRAME
    df_previsioni = pd.DataFrame(np.nan, index=df_feature_stazione.index, columns=[f'{s}_cla_prob', f'{s}_cla_soglia', f'{s}_reg', f'{s}_cla+soglia_reg', f'{s}_obs_reg', f'{s}_obs_cla'])

    # === cla_prob
    X_stazione_cla = scaler_cla.transform(df_feature_stazione)
    previsone_cla_prob = modello_cla.predict(X_stazione_cla, verbose=0).squeeze()
    
    if not predict_di_ensemble:
        if config_training.getboolean('TRAINING', 'pesi_classi_cla') and config_training.get('TRAINING', 'modo_peso_classi_cla') == 'class_weight' and config_training.get('TRAINING', 'metodo_pesi_cla') == 'Caplin_arXiv_2022':
            beta_1 = pd.read_csv(f'{cartella_dati_modelli_trainati}/fold_{k}/df_beta_1.csv', index_col=0).loc[0, 'beta_1']
            previsone_cla_prob = f_ricalibrazione_Caplin(beta_1, previsone_cla_prob)
    
    # === cla_soglia
    soglia_migliore = pd.read_csv(f'{cartella_dati}/df_soglia_migliore.csv', index_col=0).iloc[0, 0]
    previsone_cla_soglia = np.where(previsone_cla_prob > soglia_migliore, 1, 0).squeeze()
    
    # === reg
    X_stazione_reg = scaler_reg.transform(df_feature_stazione)
    previsone_reg = modello_reg.predict(X_stazione_reg, verbose=0).squeeze()
    previsone_reg = np.where(previsone_reg >= soglia_migliore, previsone_reg, 0)
    
    if config_training.getboolean('TRAINING', 'scalo_il_target_reg'):
        scaler_y_reg = pickle.load(open(f'{cartella_dati_modelli_trainati}/fold_{k}/scaler_y_reg.pkl', 'rb'))
        previsone_reg = scaler_y_reg.inverse_transform(np.reshape(previsone_reg, (previsone_reg.shape[0], 1))).squeeze()
    
    #### Commento solo per vedere cosa fa nella classificazione
    # assert not np.sum(previsone_reg) == 0, f'La previsone del regressore per la stazione {s} da tutti zero. Controlla.'
    
    # === cla+soglia_reg
    df_previsione_cla_soglia_reg = pd.DataFrame(np.where(previsone_cla_soglia == 0, 0, previsone_reg), columns=[f'{s}_cla+soglia_reg'], index=df_feature_stazione.index)

    ### ↓↓↓ Prima ↓↓↓
    # tmp = pd.concat([df_indici_stazione, pd.DataFrame(previsone_cla_soglia, index=df_indici_stazione.index)], axis=1)
    # indici_previsione_pioggia = tmp['indici'][tmp[0] > 0].values # 0 è il nome della colonna di "previsione_cla_soglia"
    # del (tmp)
    
    # df_previsione_cla_soglia = pd.DataFrame(previsone_cla_soglia, index=df_osservato_cla.index, columns=['df_previsione_cla_soglia_reg'])
    # df_previsione_cla_0 = df_previsione_cla_soglia[df_previsione_cla_soglia == 0].dropna()
    # df_previsione_reg_1 = pd.DataFrame(previsone_reg[indici_previsione_pioggia], index=df_osservato_reg.iloc[indici_previsione_pioggia].index, columns=['df_previsione_cla_soglia_reg'])
    
    # assert df_previsione_cla_0.shape[0] + df_previsione_reg_1.shape[0] == df_feature_stazione.shape[0]

    # df_previsione_cla_soglia_reg = pd.concat([df_previsione_cla_0, df_previsione_reg_1], axis=0).sort_index()
    ### ↑↑↑ Prima ↑↑↑

    ### UNISCO LE PREVISIONI IN UN UNICO DATAFRAME
    df_previsioni[f'{s}_cla_prob']       = pd.DataFrame(previsone_cla_prob, index=df_feature_stazione.index)
    df_previsioni[f'{s}_cla_soglia']     = pd.DataFrame(previsone_cla_soglia, index=df_feature_stazione.index)
    df_previsioni[f'{s}_reg']            = pd.DataFrame(previsone_reg, index=df_feature_stazione.index)
    df_previsioni[f'{s}_cla+soglia_reg'] = df_previsione_cla_soglia_reg
    df_previsioni[f'{s}_obs_reg']        = df_osservato_reg
    df_previsioni[f'{s}_obs_cla']        = df_osservato_cla

    df_previsioni = df_previsioni.astype(float)
    df_previsioni = df_previsioni.reindex(pd.date_range('2020-01-01', '2024-01-01', freq=f'{cumulata_da_prevedere}h'))
    
    return df_previsioni
