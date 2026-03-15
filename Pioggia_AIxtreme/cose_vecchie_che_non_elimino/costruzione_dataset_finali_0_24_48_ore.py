'''
Descrizione:
    
    metto insieme i dati estratti dallo script "estrazione_dati_{modello}.py" per avere i dataset
    a 0-24 e 24-48 ore

'''

import os
import time
import warnings

import numpy as np
import pandas as pd

from metpy.units import units
from metpy.calc import relative_humidity_from_mixing_ratio
from metpy.calc import wind_direction

from datetime import datetime

warnings.filterwarnings('ignore')

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')


cartella_lavoro = '/home/daniele/ARPAL/Pioggia_AIxtreme'
regione         = 'Liguria'
modello         = 'BOLAM08'
cartella_dati   = f'/media/daniele/Caradhras/Estrazioni_AIxtreme/{regione}/{modello}'
cartella_output = f'{cartella_lavoro}/Costruzione_dataset_AIxtreame/{regione}/{modello}'
os.makedirs(cartella_output, exist_ok=True)

lista_date  = pd.date_range('2020-01-01', '2023-12-31', freq='1D')
lista_tempi = pd.date_range('2020-01-01', '2023-12-31', freq='3h')

cartella_csv_stazioni = cartella_lavoro
# df_coordinate_uniche  = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_stazioni_da_estrarre_regione_{regione}.csv', index_col=0)

# !!! Le stazioni da prendere solo quelle che sono uniche, indipendentemente dal modello che scelgo
df_coordinate_dei_quattro_punti_vicini_regione_Liguria_modello_EMCWF = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_ECMWF.csv', index_col=0)
df_coordinate_dei_quattro_punti_vicini_regione_Liguria_modello_BOLAM08 = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_BOLAM08.csv', index_col=0)
df_coordinate_dei_quattro_punti_vicini_regione_Liguria_modello_GFS025 = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_GFS025.csv', index_col=0)

df_coordinate_uniche_ECMWF = df_coordinate_dei_quattro_punti_vicini_regione_Liguria_modello_EMCWF.drop_duplicates(subset=['lat_A', 'lon_A', 'lat_B', 'lon_B', 'lat_C', 'lon_C', 'lat_D', 'lon_D'])
df_coordinate_uniche_BOLAM08 = df_coordinate_dei_quattro_punti_vicini_regione_Liguria_modello_BOLAM08.drop_duplicates(subset=['lat_A', 'lon_A', 'lat_B', 'lon_B', 'lat_C', 'lon_C', 'lat_D', 'lon_D'])
df_coordinate_uniche_GFS025 = df_coordinate_dei_quattro_punti_vicini_regione_Liguria_modello_GFS025.drop_duplicates(subset=['lat_A', 'lon_A', 'lat_B', 'lon_B', 'lat_C', 'lon_C', 'lat_D', 'lon_D'])

d = [set(df_coordinate_uniche_ECMWF.index.tolist()), set(df_coordinate_uniche_BOLAM08.index.tolist()), set(df_coordinate_uniche_GFS025.index.tolist())]
stazioni_veramente_uniche = sorted(list(set.intersection(*[set(x) for x in d])))

df_punti_modello      = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{modello}.csv', index_col=0)
# df_coordinate         = df_punti_modello.loc[df_coordinate_uniche.index]
df_coordinate         = df_punti_modello.loc[stazioni_veramente_uniche]

# assert sorted(os.listdir(cartella_dati)) == sorted(df_coordinate.index.tolist())

# # # #   # # # #   # # # #
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #

if modello == 'ECMWF':
    lista_cartelle_variabili = [
        'thtrop', 'cape', 'ztrop', 't',
        'u', 'v', 'q', 'w',
        'tcw', 'cp', 'mslp', 'gh',
        'tcc', 'u10', 'v10', 't2',
        'td2', 'lcc', 'mcc', 'hcc',
        'tp', 'smlt', 'cin', 'zerot',
        # 'fg10',
        # 'mx2t6sfc',
        # 'mn2t6sfc',
        # 'mx2t3sfc',
        # 'mn2t3sfc',
        # 'zsfc', è l'orografia
        # ho tolto sp
    ]
    
if modello == 'BOLAM08':
    lista_cartelle_variabili = [
        'ts', 't2', 'thetae', 'lr',
        'slhf', 'sshf', 'r2', 'u10',
        'v10', 'mslp', 'tcc100', 'hcc100',
        'mcc100', 'lcc100', 'cape', 'tp3', 'cp3',
        't', # profilo verticale
        'q', # profilo verticale
        'u', # profilo verticale
        'v', # profilo verticale
        'w', # profilo verticale
        'pv', # profilo verticale
        'gh', # profilo verticale
    ]
    
if modello == 'GFS025':
    lista_cartelle_variabili = [
        'ts', 'r2', 'mslp',
        't', # profilo verticale
        'tm', # dal suolo
        'r', # profilo verticale
        'u', # profilo verticale
        'um', # dal suolo
        'v', # profilo verticale
        'vm', # dal suolo
        'gh', # profilo verticale
        # 'PRES_P0_L1_GLL0': '', # ???
        # 'PRES_P0_L103_GLL0': '', # ??? a 80 metri
        # 'APCP_P8_L1_GLL0_acc': 'tp3', # è una cumulata a 3 in questo caso (se mi limito a +48) ## !!! ha problemi a leggere queste variabili, non le estraggo o le estraggo dopo
        # 'ACPCP_P8_L1_GLL0_acc': 'cp3', # è una cumulata a 3 in questo caso (se mi limito a +48) ## !!! ha problemi a leggere queste variabili, non le estraggo o le estraggo dopo
        # 'DSWRF_P8_L1_GLL0_avg': 'dswrf',
        # 'USWRF_P8_L1_GLL0_avg': 'uswrf',
        # 'DLWRF_P8_L1_GLL0_avg': 'dlwrf',
        # 'ULWRF_P8_L1_GLL0_avg': 'ulwrf',
    ]

# %%

# # # #   # # # #   # # # #
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #

# lista_feature_modello = []
# stazione_da_usare_come_template = 'AGORR' # se regione == 'Liguria'

# for variabile in lista_cartelle_variabili:
#     cartella_variabile = f'{cartella_dati}/{stazione_da_usare_come_template}/{variabile}'
#     ss
#     a = pd.read_csv(f'{cartella_variabile}/{sorted(os.listdir(cartella_variabile))[0]}', index_col=0, parse_dates=True)
#     feature_variabile = [f'a.columns.tolist()

# # # #   # # # #   # # # #
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #

# --- Questo ciclo qui sotto è comune a tutti i modelli
lista_stazioni = sorted(df_coordinate.index.tolist())

for stazione in lista_stazioni:
    # --- Controllo se ho già creato i file uniti per {stazione}
    condizioni_esistenza_file_stazione = [
        os.path.exists(f'{cartella_output}/df_0_24_{stazione}_{modello}_{regione}.csv'),
        os.path.exists(f'{cartella_output}/df_24_48_{stazione}_{modello}_{regione}.csv')
    ]

    if all(condizioni_esistenza_file_stazione):
        print(f'I file della stazione {stazione} ci sono già. Continuo.')
        continue

    df_0_24_stazione  = pd.DataFrame()
    df_24_48_stazione = pd.DataFrame()

    for variabile in lista_cartelle_variabili:
        print(f'{stazione} [{lista_stazioni.index(stazione)+1}/{len(lista_stazioni)}] - {variabile} [{lista_cartelle_variabili.index(variabile)+1}/{len(lista_cartelle_variabili)}]')
        lista_dati_estratti_stazione_variabile = sorted(os.listdir(f'{cartella_dati}/{stazione}/{variabile}'))

        df_0_24_stazione_variabile  = pd.DataFrame()
        df_24_48_stazione_variabile = pd.DataFrame()

        for tempo in lista_dati_estratti_stazione_variabile:
            fmt_tempo = pd.to_datetime(tempo, format='%Y_%m_%d_%H-%M-%S.csv')
            range_0_24  = pd.date_range(fmt_tempo + pd.DateOffset(hours=3), fmt_tempo + pd.DateOffset(hours=24), freq='3h')
            range_24_48 = pd.date_range(fmt_tempo + pd.DateOffset(hours=24 + 3), fmt_tempo + pd.DateOffset(hours=48), freq='3h')

            try:
                df = pd.read_csv(f'{cartella_dati}/{stazione}/{variabile}/{tempo}', index_col=0, parse_dates=True)
            except pd.errors.EmptyDataError:
                os.system(f'rm {cartella_dati}/{stazione}/{variabile}/{tempo}')
                continue
            
            df.columns = [f'{x}_{stazione}' for x in df.columns]

            # --- Faccio un reindex perché alcuni istanti possono mancare
            df = df.reindex(pd.date_range(fmt_tempo, fmt_tempo + pd.DateOffset(hours=48), freq='3h'))

            # --- Tolgo l'analisi delle 00 UTC
            df = df.loc[pd.date_range(fmt_tempo + pd.DateOffset(hours=3), fmt_tempo + pd.DateOffset(hours=48), freq='3h')]

            # --- Divido df per avere un dataset 0-24 e uno 24-48
            df_0_24_tempo  = df.loc[range_0_24]
            df_24_48_tempo = df.loc[range_24_48]

            df_0_24_stazione_variabile  = pd.concat([df_0_24_stazione_variabile, df_0_24_tempo], axis=0)
            df_24_48_stazione_variabile = pd.concat([df_24_48_stazione_variabile, df_24_48_tempo], axis=0)

        df_0_24_stazione = pd.concat([df_0_24_stazione, df_0_24_stazione_variabile], axis=1)
        df_24_48_stazione = pd.concat([df_24_48_stazione, df_24_48_stazione_variabile], axis=1)

    df_0_24_stazione.to_csv(f'{cartella_output}/df_0_24_{stazione}_{modello}_{regione}.csv', mode='w', header=True, index=True, na_rep=np.nan)
    df_24_48_stazione.to_csv(f'{cartella_output}/df_24_48_{stazione}_{modello}_{regione}.csv', mode='w', header=True, index=True, na_rep=np.nan)

# # # #   # # # #   # # # #
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #

# %% Mancano altri passaggi per finire la costruzione del dataset

lista_file_0_24_48 = sorted(os.listdir(cartella_output))
cartella_output_controllo_1 = f'{cartella_lavoro}/Costruzione_dataset_AIxtreame/{regione}/{modello}_controllati_1'
os.makedirs(cartella_output_controllo_1, exist_ok=True)

if modello == 'ECMWF':
    
    # --- Controllo 1. Mi assicuro che i float abbiano al più due cifre signiicative.
    #     Ad esempio che 273.25634975 sia portato a 273.25 e che 0.000846734 sia portato a 0.00084
    #     Per farlo non posso far altro che portare q [g/kg] in [kg/kg] moltiplicanto per 1000
    
    # --- Controllo 2. Tolgo le variabili che contengono almeno una percentuale di NaN
    
    # --- Controllo 3. Tolgo le colonne del cin se sono presenti
    #     Questo controllo risulta un po' superfluo in quanto il controllo 2 dovrebbe già togliere il cin
    #     ma comunque lo tengo lo stesso
    
    # --- Controllo 4. Tolgo le colonne con 'cp_' e 'tp_' perché hanno dei problemi
    
    for file_csv in lista_file_0_24_48:
        # --- Controllo se ho già creato i file per {file_csv}
        condizioni_esistenza_file_csv = [
            os.path.exists(f'{cartella_output_controllo_1}/{file_csv}'),
            os.path.exists(f'{cartella_output_controllo_1}/{file_csv}')
        ]
    
        if all(condizioni_esistenza_file_csv):
            print(f'I file per {file_csv} ci sono già. Continuo.')
            continue
    
        print(file_csv)
    
        df_file_csv = pd.read_csv(f'{cartella_output}/{file_csv}', index_col=0, parse_dates=True)
        
        # --- Reindex                                       >>>>> dalle 03
        df_file_csv = df_file_csv.reindex(pd.date_range(lista_tempi[1], lista_tempi[-1] + pd.DateOffset(hours=24), freq='3h'))
    
        # --- Controllo 1.
        for colonna in df_file_csv:
            if colonna.startswith('q_'):
                df_file_csv[colonna] = df_file_csv[colonna] * 1000
    
        # --- Controllo 2
        soglia_percentuale_di_nan_in_colonna = 0.2
        # !!! Nel dropna qui sotto va messo "1 - " perché ci si riferisce ai non-NaN minimi
        df_processato = df_file_csv.dropna(axis=1, thresh=int((1 - soglia_percentuale_di_nan_in_colonna) * len(df_file_csv)))
        # colonne_tolte = [x for x in df_file_csv.columns if x not in set(df_processato.columns)]
        # print('\nSono state eliminate queste colonne:')
        # for i in colonne_tolte:
        #     print(i)
    
        # --- Controllo 3.
        df_processato = df_processato.loc[:, ~df_processato.columns.str.startswith('cin_')]
    
        # --- Controllo 4.
        # TODO quando risolvo con queste variabili usando CDO tolgo queste due righe
        df_processato = df_processato.loc[:, ~df_processato.columns.str.startswith('cp_')]
        df_processato = df_processato.loc[:, ~df_processato.columns.str.startswith('tp_')]
    
        # --- Salvo a fine controllo
        df_processato = df_processato.round(2)
        df_processato.to_csv(f'{cartella_output_controllo_1}/{file_csv}', mode='w', header=True, index=True, na_rep=np.nan)

# # # #   # # # #   # # # #
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #

elif modello == 'BOLAM08':

    # --- Controllo 1. Mi assicuro che i float abbiano al più due cifre signiicative.
    #     Ad esempio che 273.25634975 sia portato a 273.25 e che 0.000846734 sia portato a 0.00084
    #     Per farlo non posso far altro che portare q [kg/kg] in [g/kg] moltiplicanto per 1000
    
    # --- Controllo 2. Tolgo le variabili che contengono almeno una percentuale di NaN
    
    # --- Controllo 3. Tolgo le colonne con 'lr_' perché hanno dei problemi
    
    for file_csv in lista_file_0_24_48:
        # --- Controllo se ho già creato i file per {file_csv}
        condizioni_esistenza_file_csv = [
            os.path.exists(f'{cartella_output_controllo_1}/{file_csv}'),
            os.path.exists(f'{cartella_output_controllo_1}/{file_csv}')
        ]
    
        if all(condizioni_esistenza_file_csv):
            print(f'I file per {file_csv} ci sono già. Continuo.')
            continue
    
        print(file_csv)
    
        df_file_csv = pd.read_csv(f'{cartella_output}/{file_csv}', index_col=0, parse_dates=True)
        
        # --- Reindex                                       >>>>> dalle 03
        df_file_csv = df_file_csv.reindex(pd.date_range(lista_tempi[1], lista_tempi[-1] + pd.DateOffset(hours=24), freq='3h'))
    
        # --- Controllo 1.
        for colonna in df_file_csv:
            if colonna.startswith('q_'):
                df_file_csv[colonna] = df_file_csv[colonna] * 1000
    
        # --- Controllo 2.
        soglia_percentuale_di_nan_in_colonna = 0.2
        # !!! Nel dropna qui sotto va messo "1 - " perché ci si riferisce ai non-NaN minimi
        df_processato = df_file_csv.dropna(axis=1, thresh=int((1 - soglia_percentuale_di_nan_in_colonna) * len(df_file_csv)))
        # colonne_tolte = [x for x in df_file_csv.columns if x not in set(df_processato.columns)]
        # print('\nSono state eliminate queste colonne:')
        # for i in colonne_tolte:
        #     print(i)
    
        # --- Controllo 3.
        df_processato = df_processato.loc[:, ~df_processato.columns.str.startswith('lr_')]
    
        # --- Salvo a fine controllo
        df_processato = df_processato.round(2)
        df_processato.to_csv(f'{cartella_output_controllo_1}/{file_csv}', mode='w', header=True, index=True, na_rep=np.nan)
    
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #

elif modello == 'GFS025':
    # --- Controllo 1. Tolgo le variabili che contengono almeno una percentuale di NaN
    
    for file_csv in lista_file_0_24_48:
        # --- Controllo se ho già creato i file per {file_csv}
        condizioni_esistenza_file_csv = [
            os.path.exists(f'{cartella_output_controllo_1}/{file_csv}'),
            os.path.exists(f'{cartella_output_controllo_1}/{file_csv}')
        ]
    
        if all(condizioni_esistenza_file_csv):
            print(f'I file per {file_csv} ci sono già. Continuo.')
            continue
    
        print(file_csv)
    
        df_file_csv = pd.read_csv(f'{cartella_output}/{file_csv}', index_col=0, parse_dates=True)
        
        # --- Reindex                                       >>>>> dalle 03
        df_file_csv = df_file_csv.reindex(pd.date_range(lista_tempi[1], lista_tempi[-1] + pd.DateOffset(hours=24), freq='3h'))
    
        # --- Controllo 1
        soglia_percentuale_di_nan_in_colonna = 0.2
        # !!! Nel dropna qui sotto va messo "1 - " perché ci si riferisce ai non-NaN minimi
        df_processato = df_file_csv.dropna(axis=1, thresh=int((1 - soglia_percentuale_di_nan_in_colonna) * len(df_file_csv)))
        # colonne_tolte = [x for x in df_file_csv.columns if x not in set(df_processato.columns)]
        # print('\nSono state eliminate queste colonne:')
        # for i in colonne_tolte:
        #     print(i)
    
        # --- Salvo a fine controllo
        df_processato = df_processato.round(2)
        df_processato.to_csv(f'{cartella_output_controllo_1}/{file_csv}', mode='w', header=True, index=True, na_rep=np.nan)

# # # #   # # # #   # # # #
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #

# %% Aggiungo altre variabili ai dataset

# !!! In realtà ce ne sarebbero molte altre ma non è detto che possa sempre
#     calcolarle con i dati che ho (vedi mail 'variabili per calibrazione vento' su gmail)

lista_file_0_24_48 = sorted(os.listdir(cartella_output_controllo_1))
cartella_output_controllo_2 = f'{cartella_lavoro}/Costruzione_dataset_AIxtreame/{regione}/{modello}_controllati_2'
os.makedirs(cartella_output_controllo_2, exist_ok=True)

for file_csv in lista_file_0_24_48:
    # --- Controllo se ho già creato i file per {file_csv}
    condizioni_esistenza_file_csv = [
        os.path.exists(f'{cartella_output_controllo_2}/{file_csv}'),
        os.path.exists(f'{cartella_output_controllo_2}/{file_csv}')
    ]

    if all(condizioni_esistenza_file_csv):
        print(f'I file per {file_csv} ci sono già. Continuo.')
        continue
    
    print(file_csv)

    df_file_csv = pd.read_csv(f'{cartella_output_controllo_1}/{file_csv}', index_col=0, parse_dates=True)

    # --- Modulo e direzione del vento a 10 metri
    if modello == 'GFS025': # !!! Solo il GFS ha le quote 80 e 100 m
        stazione = file_csv.split('_')[3]
        for punto in ['A', 'B', 'C', 'D']:
            df_file_csv = df_file_csv.rename(columns={f'um_10m_{punto}_{stazione}': f'u10_{punto}_{stazione}',
                                                      f'um_80m_{punto}_{stazione}': f'u80_{punto}_{stazione}',
                                                      f'um_100m_{punto}_{stazione}': f'u100_{punto}_{stazione}',
                                                      f'vm_10m_{punto}_{stazione}': f'v10_{punto}_{stazione}',
                                                      f'vm_80m_{punto}_{stazione}': f'v80_{punto}_{stazione}',
                                                      f'vm_100m_{punto}_{stazione}': f'v100_{punto}_{stazione}'})

            df_file_csv = df_file_csv.rename(columns={f'tm_2m_{punto}_{stazione}': f't2_{punto}_{stazione}',
                                                      f'tm_80m_{punto}_{stazione}': f't80_{punto}_{stazione}',
                                                      f'tm_100m_{punto}_{stazione}': f't100_{punto}_{stazione}'})
            
        for q in [10, 80, 100]:
            df_u = df_file_csv[[x for x in df_file_csv.columns if x.startswith(f'u{q}_')]]
            df_v = df_file_csv[[x for x in df_file_csv.columns if x.startswith(f'v{q}_')]]
            
            # Vedo se le colonne sono correttamente accoppiate. Faccio x[1:] perché
            # tolgo 'u_' e 'v_'
            assert [x[1:] for x in df_u.columns] == [x[1:] for x in df_v.columns]
        
            for col_u, col_v in zip(df_u.columns, df_v.columns):
                assert col_u[1:] == col_v[1:]

                if not q == 100:
                    df_file_csv[f'ws{q}_{col_u[4:]}'] = np.sqrt(df_u[col_u] ** 2 + df_v[col_v] ** 2)
                    df_file_csv[f'dir{q}_{col_u[4:]}'] = np.deg2rad(wind_direction(df_u[col_u].values * units('m/s'), df_v[col_v].values * units('m/s'), convention='from').magnitude)

                else:
                    df_file_csv[f'ws{q}_{col_u[5:]}'] = np.sqrt(df_u[col_u] ** 2 + df_v[col_v] ** 2)
                    df_file_csv[f'dir{q}_{col_u[5:]}'] = np.deg2rad(wind_direction(df_u[col_u].values * units('m/s'), df_v[col_v].values * units('m/s'), convention='from').magnitude)
                    
    else:
        df_u = df_file_csv[[x for x in df_file_csv.columns if x.startswith('u10_')]]
        df_v = df_file_csv[[x for x in df_file_csv.columns if x.startswith('v10_')]]
        
        # Vedo se le colonne sono correttamente accoppiate. Faccio x[1:] perché
        # tolgo 'u_' e 'v_'
        assert [x[1:] for x in df_u.columns] == [x[1:] for x in df_v.columns]
    
        for col_u, col_v in zip(df_u.columns, df_v.columns):
            assert col_u[1:] == col_v[1:]

            df_file_csv[f'ws10_{col_u[4:]}'] = np.sqrt(df_u[col_u] ** 2 + df_v[col_v] ** 2)
            df_file_csv[f'dir10_{col_u[4:]}'] = np.deg2rad(wind_direction(df_u[col_u].values*units('m/s'), df_v[col_v].values*units('m/s'), convention='from').magnitude)

    # --- Modulo e direzione del vento in quota
    df_u = df_file_csv[[x for x in df_file_csv.columns if x.startswith('u_')]]
    df_v = df_file_csv[[x for x in df_file_csv.columns if x.startswith('v_')]]

    # Vedo se le colonne sono correttamente accoppiate. Faccio x[1:] perché
    # tolgo 'u_' e 'v_'
    assert [x[1:] for x in df_u.columns] == [x[1:] for x in df_v.columns]

    for col_u, col_v in zip(df_u.columns, df_v.columns):
        assert col_u[1:] == col_v[1:]
        df_file_csv[f'ws_{col_u[2:]}'] = np.sqrt(df_u[col_u] ** 2 + df_v[col_v] ** 2)
        df_file_csv[f'dir_{col_u[2:]}'] = np.deg2rad(wind_direction(df_u[col_u].values*units('m/s'), df_v[col_v].values*units('m/s'), convention='from').magnitude)
    
    # --- Seno e coseno dell'ora e del mese
    ora  = df_file_csv.index.hour
    mese = df_file_csv.index.month

    df_file_csv['cosh'] = np.cos(2 * np.pi * ora / 23.0)
    df_file_csv['sinh'] = np.sin(2 * np.pi * ora / 23.0)
    df_file_csv['cosm'] = np.cos(2 * np.pi * mese / 12.0)
    df_file_csv['sinm'] = np.sin(2 * np.pi * mese / 12.0)

    # --- Tolgo tutto quello che è al di sopra di 300 hPa
    hPa_da_togliere = [200, 250]
    for hPa in hPa_da_togliere:
        df_file_csv = df_file_csv.loc[:, ~df_file_csv.columns.str.contains(pat=str(hPa))]
        
    # --- La mslp la porto in hPa invece che in Pa
    df_file_csv[[x for x in df_file_csv.columns if x.startswith('mslp_')]] = df_file_csv.loc[:, [x for x in df_file_csv.columns if x.startswith('mslp_')]] / 100
        
    # --- Umidità relativa in quota
    if not modello == 'GFS025':
        df_t = df_file_csv[[x for x in df_file_csv.columns if x.startswith('t_')]]
        df_q = df_file_csv[[x for x in df_file_csv.columns if x.startswith('q_')]] / 1000
    
        assert [x[1:] for x in df_t.columns] == [x[1:] for x in df_q.columns]
    
        for lev, col_t, col_q in zip([int(x.split('_')[1]) for x in df_t], df_t.columns, df_q.columns):
            assert col_t[1:] == col_q[1:]
            df_file_csv[f'rh_{col_t[2:]}'] = np.array(relative_humidity_from_mixing_ratio(lev * units.hPa, df_t[col_t].values * units.K, df_q[col_q].values).to('percent'))

    else:
        lista_colonne_r_da_rinominare = [x for x in df_file_csv.columns if x.startswith('r_')]
        
        for r in lista_colonne_r_da_rinominare:
            df_file_csv = df_file_csv.rename(columns={r: f'{r[0]}h_{r[2:]}'})

    if modello == 'BOLAM08':
        stazione = file_csv.split('_')[3]
        for punto in ['A', 'B', 'C', 'D']:
            for t in ['tcc100', 'hcc100', 'mcc100', 'lcc100']:
                df_file_csv = df_file_csv.rename(columns={f'{t}_{punto}_{stazione}': f'{t[:3]}_{punto}_{stazione}'})

    # --- Salvo a fine controllo, moltiplico tutto per 100 per togliere le virgole, toglo i Nan e li sostituisco con -9999, converto in int e comprimo i .csv
    #     In questo modo ho .csv che pesano circa 8 MB invece di > 20 MB
    df_processato = df_file_csv.round(2)
    
    df_processato = df_processato * 100
    df_processato = df_processato.replace(np.nan, -9999)
    df_processato = df_processato.astype(int)

    df_processato.to_csv(f'{cartella_output_controllo_2}/{file_csv}', mode='w', header=True, index=True, na_rep=np.nan, compression='gzip')

# # # #   # # # #   # # # #
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #

# %% Aggiungo in coda gli osservati

# lista_file_0_24_48 = sorted(os.listdir(cartella_output_controllo_3))
# cartella_output_controllo_3 = f'{cartella_lavoro}/Costruzione_dataset_AIxtreame/{regione}/{modello}_controllati_2'
# os.makedirs(cartella_output_controllo_2, exist_ok=True)

cartella_osservati_prec_3h     = f'/home/daniele/ARPAL/Dati_progetto_ARPAL_Mazzino/{regione}/Dati_postprocessati/precipitazione/3H'
cartella_osservati_modulo      = f'/home/daniele/ARPAL/Dati_progetto_ARPAL_Mazzino/{regione}/Dati_postprocessati/modulo'
cartella_osservati_direzione   = f'/home/daniele/ARPAL/Dati_progetto_ARPAL_Mazzino/{regione}/Dati_postprocessati/direzione'
cartella_osservati_temperatura = f'/home/daniele/ARPAL/Dati_progetto_ARPAL_Mazzino/{regione}/Dati_postprocessati/temperatura'

cartella_output_controllo_3 = f'{cartella_lavoro}/Costruzione_dataset_AIxtreame/{regione}/{modello}_controllati_3'
os.makedirs(cartella_output_controllo_3, exist_ok=True)

for t in ['0_24', '24_48']:
    lista_file_t = sorted([x for x in os.listdir(cartella_output_controllo_2) if t in x])
    
    for file_t in lista_file_t:
        stazione = file_t.split('_')[3]
        
        if os.path.exists(f'{cartella_output_controllo_3}/{file_t}'):
            continue
        
        df_variabili_modello = pd.read_csv(f'{cartella_output_controllo_2}/{file_t}', index_col=0, parse_dates=True, compression='gzip')

        lista_cartelle_obs = [cartella_osservati_prec_3h, cartella_osservati_modulo, cartella_osservati_direzione, cartella_osservati_temperatura]
        for cartella_obs in lista_cartelle_obs:
            print(f'{t} - {file_t} [{lista_file_t.index(file_t)+1}/{len(lista_file_t)}] - {cartella_obs} [{lista_cartelle_obs.index(cartella_obs)+1}/{len(lista_cartelle_obs)}]')
            
            try:
                df_osservato = pd.read_csv(f'{cartella_obs}/{stazione}.csv', index_col=0, parse_dates=True) * 100
                df_osservato = df_osservato.loc[lista_tempi]
            except FileNotFoundError:
                continue

            df_variabili_modello = pd.concat([df_variabili_modello, df_osservato], axis=1)
            
        df_variabili_modello = df_variabili_modello.replace(np.nan, -9999)
        df_variabili_modello.to_csv(f'{cartella_output_controllo_3}/{file_t}', mode='w', header=True, index=True, na_rep=np.nan, compression='gzip')

# %% Creazione dataframe con coordinate

df_coordinate = pd.read_csv(f'/home/daniele/ARPAL/Dati_progetto_ARPAL_Mazzino/{regione}/Dati_postprocessati/df_coordinate_{regione}.csv', index_col=0)
df_coordinate = df_coordinate[['Latitude', 'Longitude', 'Altitude']]
df_quota = pd.read_csv(f'/home/daniele/ARPAL/Dati_progetto_ARPAL_Mazzino/{regione}/Dati_postprocessati/df_coordinate_{regione}.csv', index_col=0)

nomi_colonne_osservati = ['Temperatura [°C]', 'Precipitazione [mm/3h]', 'Modulo [m/s]', 'Direzione [°N]']

for i in nomi_colonne_osservati:
    df_coordinate[i] = False

for i in [x for x in os.listdir(cartella_output_controllo_3) if '0_24' in x]:
    print(i)
    stazione = i.split('_')[3]
    df = pd.read_csv(f'{cartella_output_controllo_3}/{i}', index_col=0, parse_dates=True, compression='gzip')
    df_coordinate.loc[stazione, 'Altitude'] = df_quota.loc[stazione, 'Altitude']

    for j in nomi_colonne_osservati:
        if j in df.columns:
            df_coordinate.loc[stazione, j] = True

df_coordinate = df_coordinate.loc[stazioni_veramente_uniche] # !!!
df_coordinate.to_csv(f'{cartella_lavoro}/Costruzione_dataset_AIxtreame/{regione}/df_coordinate_estrazioni_{regione}.csv', mode='w', index=True, header=True, na_rep=np.nan)

# %% Creo un df riassuntivo sulle variabili che ho a disposizione su tutti i modelli
stazione = 'AGORR'
colonne_in_comune = []
modelli = ['ECMWF', 'GFS025', 'BOLAM08']
for modello in modelli:
    df_modello = pd.read_csv(f'{cartella_lavoro}/Costruzione_dataset_AIxtreame/{regione}/{modello}_controllati_2/df_0_24_{stazione}_{modello}_{regione}.csv', index_col=0, parse_dates=True, compression='gzip')
    colonne = sorted(list(set([f"{x.split('_')[0]}_" for x in df_modello.columns.tolist() if '_' in x]))) + ['sinh', 'cosh', 'sinm', 'cosm']
    colonne_in_comune = colonne_in_comune + colonne
    
indici = sorted(list(set(colonne_in_comune)))
df = pd.DataFrame(False, index=indici, columns=modelli)

for modello in ['ECMWF', 'GFS025', 'BOLAM08']:
    df_modello = pd.read_csv(f'{cartella_lavoro}/Costruzione_dataset_AIxtreame/{regione}/{modello}_controllati_2/df_0_24_{stazione}_{modello}_{regione}.csv', index_col=0, parse_dates=True, compression='gzip')
    colonne = sorted(list(set([f"{x.split('_')[0]}_" for x in df_modello.columns.tolist() if '_' in x]))) + ['sinh', 'cosh', 'sinm', 'cosm']

    for c in colonne:
        df.loc[c, modello] = True
        
df.to_csv(f'{cartella_lavoro}/Costruzione_dataset_AIxtreame/{regione}/df_feature_dei_modelli_{regione}.csv', index=True, header=True, mode='w', na_rep=np.nan)

# for i in df.index:
#     if df.loc[i].all():
#         print(i)

# %% Duplico le stazioni che avevano gli stessi 4 punti
'''
Le cose sono cambiate (e si sono semplificate). Vedi "Cella aggiunta successivamente [23 marzo 2024]" in trovo_estrazioni_uniche.py
Non c'è quindi nemmeno bisogno di prendere le stazioni più significative. Quelle 3 che erano dei doppioni.
Questo blocco non serve più.
'''

# !!! Vedi script 'trovo_estrazioni_uniche.py', mi devo basare sul GFS025 che è quello a più bassa risoluzione
# !!! In realtà questo è vero ma alla fine di tutto. Per ora considero ogni modello a se stante e solo quando
#     devo allenare faccio quel ragionamento su GFS025
#     -> CONTRORDINE !!! Non posso perché l'estrazione originaria è stata fatta con le informazioni del GFS025

# df_punti_unici                         = pd.read_csv(f'{cartella_lavoro}/df_coordinate_stazioni_da_estrarre_regione_{regione}.csv', index_col=0)
# df_coordinate_dei_quattro_punti_vicini = pd.read_csv(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_GFS025.csv', index_col=0)

# dict_punti_unici = {x: [] for x in df_punti_unici.index}

# for i in df_punti_unici.index:
#     print(f'\nCerco i punti uguali a {i}')
    
#     for j in df_coordinate_dei_quattro_punti_vicini.index:
#         if i == j:
#             continue
        
#         else:
#             lista_condizioni = [
#                 df_coordinate_dei_quattro_punti_vicini.loc[i, 'lat_A'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lat_A'],
#                 df_coordinate_dei_quattro_punti_vicini.loc[i, 'lon_A'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lon_A'],
#                 df_coordinate_dei_quattro_punti_vicini.loc[i, 'lat_B'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lat_B'],
#                 df_coordinate_dei_quattro_punti_vicini.loc[i, 'lon_B'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lon_B'],
#                 df_coordinate_dei_quattro_punti_vicini.loc[i, 'lat_C'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lat_C'],
#                 df_coordinate_dei_quattro_punti_vicini.loc[i, 'lon_C'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lon_C'],
#                 df_coordinate_dei_quattro_punti_vicini.loc[i, 'lat_D'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lat_D'],
#                 df_coordinate_dei_quattro_punti_vicini.loc[i, 'lon_D'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lon_D'],
#                 ]
            
#             if all(lista_condizioni):
#                 print(f'- La stazione {j} ha gli stessi punti del modello {modello} di {i}')
#                 dict_punti_unici[i].append(j)


# for i in dict_punti_unici:
#     print(f'{i} - [{list(dict_punti_unici.keys()).index(i)+1}/{len(dict_punti_unici)}]')
#     stazioni_gemelle = dict_punti_unici[i]
    
#     if stazioni_gemelle: # non è una lista vuota, allora:
        
#         for j in stazioni_gemelle:
#             assert os.path.exists(f'{cartella_output_controllo_2}/df_0_24_{i}_{modello}_{regione}.csv')
#             assert os.path.exists(f'{cartella_output_controllo_2}/df_24_48_{i}_{modello}_{regione}.csv')
            
#             comando = f'cp {cartella_output_controllo_2}/df_0_24_{i}_{modello}_{regione}.csv {cartella_output_controllo_2}/df_0_24_{j}_{modello}_{regione}.csv'
#             os.system(comando)
            
#             comando = f'cp {cartella_output_controllo_2}/df_24_48_{i}_{modello}_{regione}.csv {cartella_output_controllo_2}/df_24_48_{j}_{modello}_{regione}.csv'
#             os.system(comando)
    

# # !!! Sembra che non si siano creati dei file... alla fine dovrei avere in {cartella_output_controllo_2} 418 file, invece sono 408
# lista_file_creati = sorted(os.listdir(cartella_output_controllo_2))
# stazioni_mancanti = []

# for i in df_coordinate_dei_quattro_punti_vicini.index:

#     if not any([i in x for x  in lista_file_creati]):
#         print(f'Manca la stazione {i}')
#         stazioni_mancanti.append(i)
        
# !!! Non è un errore, ma devo rivedere la riga 390 di 'trovo_estrazioni_uniche.py'

# # # #   # # # #   # # # #
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #

# %% Prendo le stazioni più rappresentative

# !!! Lo faccio sul vento a 10 metri perché non ho la precipitazione

# cartella_osservati = f'/home/daniele/ARPAL/Dati_progetto_ARPAL_Mazzino/{regione}/Dati_postprocessati/modulo'
# df_matrice_rappresentativa = df.DataFrame(np.nan, index=df_coordinate_dei_quattro_punti_vicini.index, columns=['Abs_Bias', 'Pearson', 'PearsonxAbs_bias'])

# !!! Non si può fare perché non tutte le stazioni hanno il pluviometro e soprattutto non tutte le stazioni hanno l'anemometro.

# # # #   # # # #   # # # #
# # # #   # # # #   # # # #
# # # #   # # # #   # # # #

# %% Unisco tutto in un unico file

# df_totale_0_24  = pd.DataFrame()
# df_totale_24_48 = pd.DataFrame()

# lista_file_0_24  = [x for x in os.listdir(cartella_output_controllo_2) if '0_24' in x]
# lista_file_24_48 = [x for x in os.listdir(cartella_output_controllo_2) if '24_48' in x]

# for i in lista_file_0_24: # !!! Non posso usare i file nuovi generati perchè non riesco a calcolare la rappresentatività
    # ...
    
'''
Lo evito e lo faccio dopo nel training
'''
# for t in ['0_24', '24_48']:
#     df_totale = pd.DataFrame()
    
#     for i in df_coordinate.index:
#         print(f'{t} - {i} - [{list(df_coordinate.index).index(i)+1}/{len(df_coordinate)}]')
#         # !!! compression='gzip' perché è il modo in cui li ho creati
#         df = pd.read_csv(f'{cartella_output_controllo_2}/df_{t}_{i}_{modello}_{regione}.csv', index_col=0, parse_dates=True, compression='gzip')
        
#         df_totale = pd.concat([df_totale, df], axis=1)
        
#     df_totale.to_csv(f'{cartella_lavoro}/Costruzione_dataset_AIxtreame/{regione}/df_totale_{t}_{regione}_{modello}.csv')
        
# !!! Il un dataset totale è un po' troppo grande e a fatica riesco a generarlo. Quando sarà di fare il training dovrò comunque dividere le stazioni
# quindi non serve generarne uno gigantesco.

print('\n\nDone')
