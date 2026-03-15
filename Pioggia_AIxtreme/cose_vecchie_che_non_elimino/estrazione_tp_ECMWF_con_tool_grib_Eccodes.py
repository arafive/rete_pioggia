"""Estrazione dati con i tool grib di Eccodes."""

import os
import time
import random

import numpy as np
import pandas as pd

id_script = int(time.time()) # int(time.time())
print(f'Identificativo: {id_script}\n')

def log_ciclo_for(lista_di_liste):
    """Log per un ciclo for.
    
    Parameters
    ----------
    lista_di_liste : list
        Ogni lista contiene 2 elementi:
        - il primo è l'elemento di ogni ciclo
        - il secondo è la lista iterata

    Returns
    -------
    None.

    """
    str_output = ''
    for n, i in enumerate(lista_di_liste, 1):
        sub_str = f'{i[0]} [{i[1].index(i[0]) + 1}/{len(i[1])}]'
        str_output = str_output + sub_str
        if not n == len(lista_di_liste):
            str_output = str_output + ' · '
            
    print(str_output)
    
# %%
if os.uname()[1] == 'skaftafell':
    cartella_lavoro = '/home/daniele/ARPAL/Pioggia_AIxtreme'
    cartella_HD     = '/media/daniele/Moria'
    cartella_output = '/media/daniele/Caradhras/Estrazioni_AIxtreme'
    
else: # sarò su miniera
    cartella_lavoro = '/project/meteo/DanieleC'
    cartella_HD     = cartella_lavoro
    cartella_output = f'{cartella_lavoro}/Estrazioni_AIxtreme'

regione         = 'Liguria'
modello         = 'ECMWF'
shuffola_date   = False

if not os.path.exists(cartella_HD):
    cartella_HD = '/mnt/ARC_STORICO'

lista_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')

if shuffola_date:
    random.seed(id_script)
    lista_date = [str(x) for x in lista_date]
    random.shuffle(lista_date)
    lista_date = pd.to_datetime(lista_date)

cartella_csv_stazioni = cartella_lavoro
# nome_file_coordinate = f'df_coordinate_stazioni_da_estrarre_regione_{regione}.csv' 
nome_file_coordinate = f'df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{modello}.csv'
# !!! Il nome 'coordinte_uniche' ora è fuorviante. Mi sono deciso ad estrarle tutte direttamente, anche i doppioni per sicurezza
df_coordinate_uniche = pd.read_csv(f'{cartella_csv_stazioni}/{nome_file_coordinate}', index_col=0)
df_punti_modello = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{modello}.csv', index_col=0)
df_coordinate = df_punti_modello.loc[df_coordinate_uniche.index]

dizionario_nomi_variabili = {
    # 'thtrop': {'paramId': 3, 'indicatorOfParameter': 3, 'indicatorOfTypeOfLevel': 117, 'level': 2000},
    # 'ztrop': {'paramId': 129, 'indicatorOfParameter': 129, 'indicatorOfTypeOfLevel': 117, 'level': 2000},
    'tp': {'paramId': 228, 'indicatorOfParameter': 228, 'indicatorOfTypeOfLevel': 1, 'level': 0},
    # 'cp': {'paramId': 143, 'indicatorOfParameter': 143, 'indicatorOfTypeOfLevel': 1, 'level': 0} # è quella convettiva e non la estraggo
    }

# ### Controllo approfondito delle date già fatte da passare al primo ciclo for
# if os.path.exists(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv'):
#     print('Esiste il file odierno delle date da processare.')
#     lista_date = pd.read_csv(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv', index_col=0, parse_dates=True).index
# else:
#     str_lista_date = [str(x) for x in lista_date]
#     for data in lista_date:
#         # fmt_data = f"{data.split('-')[0]}_{data.split('-')[1]}_{data.split('-')[2].split()[0]}_00-00-00"
#         fmt_data = f"{data.year}_{data.month:02d}_{data.day:02d}_00-00-00"
    
#         for stazione in df_coordinate.index:
#             # print(stazione, data)
    
#             for var in dizionario_nomi_variabili.values():
#                 # print(stazione, data, var)
#                 lista_condizioni = []
#                 if os.path.exists(f'{cartella_output}/{regione}/{modello}/{stazione}/{var}/{fmt_data}.csv'):
#                     lista_condizioni.append(True)
#                 else:
#                     lista_condizioni.append(False)
    
#         if all(lista_condizioni):
#             # print(f'La data {data} è stata totalmente estratta.')
#             str_lista_date.remove(str(data))
#         else:
#             print(f'*** La data {data} va ancora finita di processare.')
    
#     lista_date = [pd.to_datetime(x) for x in str_lista_date]
#     pd.DataFrame(index=lista_date).to_csv(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv')

# %%

'''
Questo script ha delle complessità che non sono riuscito a risolvere
'''

for data in lista_date:
    t_inizio = time.time()

    cartella_file_grib = f'{cartella_HD}/{modello}/{data.year}/{data.month:02d}/{data.day:02d}'
    nome_file_grib = f'ecmf_0.1_{data.year}{data.month:02d}{data.day:02d}00_181x161_2_20_34_50_undef_undef.grb'
    nome_file_output = f'{data.year}_{data.month:02d}_{data.day:02d}_{data.hour:02d}-{data.minute:02d}-{data.second:02d}'

    cartella_output_modello = f'{cartella_output}/{regione}/{modello}'
    os.makedirs(cartella_output_modello, exist_ok=True)
    
    cartella_output_tmp = f'{cartella_output}/{regione}/{modello}/tmp'
    os.makedirs(cartella_output_tmp, exist_ok=True)

    lista_stepRange = np.arange(0, 48+3, 3)

    for nome_corto in dizionario_nomi_variabili.keys():
        
        paramId = dizionario_nomi_variabili[nome_corto]['paramId']
        indicatorOfParameter = dizionario_nomi_variabili[nome_corto]['indicatorOfParameter']
        indicatorOfTypeOfLevel = dizionario_nomi_variabili[nome_corto]['indicatorOfTypeOfLevel']
        level = dizionario_nomi_variabili[nome_corto]['level']
        
        indici_tempo_associati_file_grib = pd.date_range(str(data), str(data + pd.DateOffset(hours=48)), freq='3h')
        dict_stazioni = {x: pd.DataFrame(np.nan, columns=[f'{nome_corto}_{x}' for x in ['A', 'B', 'C', 'D']], index=indici_tempo_associati_file_grib) for x in df_coordinate.index}
        
        for stepRange, indice_tempo in zip(lista_stepRange, indici_tempo_associati_file_grib):

            stringa_condizioni = f'paramId={paramId},indicatorOfParameter={indicatorOfParameter},indicatorOfTypeOfLevel={indicatorOfTypeOfLevel},level={level},stepRange={stepRange}'
            if nome_corto == 'tp' and stepRange == 0:
                continue
            
            log_ciclo_for([[nome_corto, list(dizionario_nomi_variabili.keys())], [data, list(lista_date)], [stepRange, list(lista_stepRange)]])

            comando = f'grib_get_data -w {stringa_condizioni} {cartella_file_grib}/{nome_file_grib} > {cartella_output_tmp}/{nome_file_grib}_{nome_file_output}.txt'
            os.system(comando)
            os.system(f"sed -i 's/ \+/,/g' {cartella_output_tmp}/{nome_file_grib}_{nome_file_output}.txt")
            df_stepRange = pd.read_csv(f'{cartella_output_tmp}/{nome_file_grib}_{nome_file_output}.txt', usecols=[1, 2, 3])

            for stazione in df_coordinate.index:
                
                cartella_output_variabile = f'{cartella_output_modello}/{stazione}/{nome_corto}'
                os.makedirs(cartella_output_variabile, exist_ok=True)
                
                if os.path.exists(f'{cartella_output_variabile}/{nome_file_output}.csv'):
                    print(f'Il file {nome_file_output}.csv della variabile {nome_corto} esiste già in {cartella_output_variabile}. Continuo.')
                    del dict_stazioni[stazione]
                    continue
        
                for lettera in ['A', 'B', 'C', 'D']:
                    lat_punto = np.round(df_coordinate.loc[stazione, f'lat_{lettera}'], 2)
                    lon_punto = np.round(df_coordinate.loc[stazione, f'lon_{lettera}'], 2)
        
                    dict_stazioni[stazione].loc[indice_tempo, f'{nome_corto}_{lettera}'] = df_stepRange[(df_stepRange['Latitude'] == lat_punto) & (df_stepRange['Longitude'] == lon_punto)]['Value'].iloc[0]
            
        for stazione in list(dict_stazioni.keys()):
            cartella_output_stazione = f'{cartella_output}/{regione}/{modello}/{stazione}'
            os.makedirs(cartella_output_stazione, exist_ok=True)

            dict_stazioni[stazione].to_csv(f'{cartella_output_stazione}/{nome_corto}/{nome_file_output}.csv', index=True, header=True, mode='w', na_rep=np.nan)
        
        print()

# TODO appena estratto tutta la tp devo calcolare la tp3

print('\n\nDone')