
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

#  ___             _          _ 
# | __|  _ _ _  __(_)___ _ _ (_)
# | _| || | ' \|_ / / _ \ ' \| |
# |_| \_,_|_||_/__|_\___/_||_|_|

def f_creazione_df_feature(cartella, nome):
    """Ritorna il dataframe delle feature dei modelli e degli indici associati."""
    df_feature = pd.read_pickle(f'{cartella}/{nome}.pkl').dropna()
    df_indici  = pd.DataFrame(np.arange(0, len(df_feature)), columns=['indici'], index=df_feature.index)

    return df_feature, df_indici


def f_perfezionamento_df_feature(df, lista_var_da_non_usare):
    """Perfezionamento dei dataframe delle feature."""
    for var_non_usare in lista_var_da_non_usare:
        print(f'Tolgo {var_non_usare}')
        df = df[df.columns.drop(list(df.filter(regex=var_non_usare)))]

    return df


def f_creazione_df_osservati(df_feature, soglia_pioggia=0.2):
    """Ritorna i dataframe degli osservati per la regressione e la classificazione."""
    df_osservato_reg_orig = df_feature.pop('Precipitazione [mm/3h]')
    df_osservato_cla = df_osservato_reg_orig.apply(lambda x: 0 if (x <= soglia_pioggia) else 1).astype(int)

    return df_osservato_reg_orig, df_osservato_cla


def f_train_test_split(df_feature, df_osservato, df_indici):
    """Train/Test split."""
    df_X_train, df_X_val, df_y_train, df_y_val, df_indici_train, df_indici_val = train_test_split(df_feature,
                                                                                                  df_osservato,
                                                                                                  df_indici,
                                                                                                  test_size=0.3,
                                                                                                  shuffle=True,
                                                                                                  random_state=777)
    
    return {
     'df_X_train': df_X_train,
     'df_X_val': df_X_val,
     'df_y_train': df_y_train,
     'df_y_val': df_y_val,
     'df_indici_train': df_indici_train,
     'df_indici_val': df_indici_val
     }
    
#########################################################################
#########################################################################

lista_var_da_non_usare = []
soglia_pioggia = 0.2
cartella_feature = '/project/meteo/DanieleC/rete_pioggia/preprocessing/Liguria/0_24/3h/k_5/anno_test_2024/anni_train_2020_2021_2022_2023/dataset_A/ECMWF/feature_pioggia_True'

for k in [1, 2, 3, 4, 5]:
    print('CARICAMENTO E PREPROCESSING DEI DATAFRAME DELLE FEATURE DEI MODELLI')
    df_feature, df_indici = f_creazione_df_feature(cartella_feature, f'train_k_{k}')

    print('PERFEZIONAMENTO DEI DATAFRAME DELLE FEATURE CON LE OPZIONI E \'lista_var_da_non_usare\'')
    df_feature = f_perfezionamento_df_feature(df_feature, lista_var_da_non_usare)

    print('ESTRAGGO GLI OSSERVATI ELIMINANDOLI DAL DATAFRAME DELLE FEATURE')
    df_osservato_reg_orig, df_osservato_cla = f_creazione_df_osservati(df_feature, soglia_pioggia=soglia_pioggia)

    dict_train_test_split = f_train_test_split(df_feature, df_osservato_cla, df_indici)
    df_X_train_cla      = dict_train_test_split['df_X_train']
    df_X_val_cla        = dict_train_test_split['df_X_val']
    df_y_train_cla      = dict_train_test_split['df_y_train']
    df_y_val_cla        = dict_train_test_split['df_y_val']
    df_indici_train_cla = dict_train_test_split['df_indici_train']
    df_indici_val_cla   = dict_train_test_split['df_indici_val']
    del (dict_train_test_split)

    ### Continua...