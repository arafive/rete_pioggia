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
    cartella_HD     = '/media/daniele/Caradhras/GFS025_FraFerra'
    cartella_output = '/media/daniele/Caradhras/Estrazioni_AIxtreme'

elif os.environ['USER'] == 'wavewatch':
    cartella_lavoro = '/home/Estrazioni_AIextreme'
    cartella_HD     = '/vhe/nasmetocean/wavewatch/wrf/gfs'
    cartella_output = '/home/Estrazioni_AIextreme'

regione         = 'Liguria'
modello         = 'GFS025'
shuffola_date   = False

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
    
#             lista_condizioni = []
#             if os.path.exists(f'{cartella_output}/{regione}/{modello}/{stazione}/tp/{fmt_data}.csv'):
#                 lista_condizioni.append(True)
#             else:
#                 lista_condizioni.append(False)
    
#         if all(lista_condizioni):
#             print(f'La data {data} è stata totalmente estratta.')
#             str_lista_date.remove(str(data))
#         else:
#             print(f'*** La data {data} va ancora finita di processare.')
    
    
#     lista_date = [pd.to_datetime(x) for x in str_lista_date]
#     pd.DataFrame(index=lista_date).to_csv(f'/tmp/df_{modello}_{time.ctime().split()[1]}_{time.ctime().split()[2]}.csv')

# print(f'\n*** len(lista_date): {len(lista_date)} ***\n')

# %%

for data in lista_date:
    t_inizio = time.time()
    cartella_file_grib = f'{cartella_HD}/{data.year}{data.month:02d}{data.day:02d}'

    if not os.path.exists(cartella_file_grib):
        continue
    
    ### Il file AAA non contiene pioggia cumulata
    if os.environ['USER'] == 'wavewatch':
        nome_da_cercare = 'GRIBFILE'
    elif os.uname()[1] == 'skaftafell':
        nome_da_cercare = 'GRIBFILEA'

    lista_file_grib = sorted([x for x in os.listdir(cartella_file_grib) if x.startswith(nome_da_cercare)])[0:17]
    
    if len(lista_file_grib) != 17:
        print(f'I file grib nella cartella {cartella_file_grib} non sono tutti e 17. Continuo.')
        continue
    
    nome_file_output = f'{data.year}_{data.month:02d}_{data.day:02d}_{data.hour:02d}-{data.minute:02d}-{data.second:02d}'
    
    cartella_output_modello = f'{cartella_output}/{regione}/{modello}'
    os.makedirs(cartella_output_modello, exist_ok=True)
    
    cartella_output_tmp = f'{cartella_output}/{regione}/{modello}/tmp'
    os.makedirs(cartella_output_tmp, exist_ok=True)

    indici_tempo_associati_file_grib = pd.date_range(str(data), str(data + pd.DateOffset(hours=48)), freq='3h')
    
    dict_stazioni = {x: pd.DataFrame(np.nan, columns=[f'tp_{x}' for x in ['A', 'B', 'C', 'D']], index=indici_tempo_associati_file_grib) for x in df_coordinate.index}

    for file_grib, indice_tempo in zip(lista_file_grib, indici_tempo_associati_file_grib):
        
        if 'AAA' in file_grib:
            continue

        os.system(f'grib_get_data -w shortName=tp,forecastTime=0 {cartella_file_grib}/{file_grib} > {cartella_output_tmp}/{file_grib}_{nome_file_output}.txt')
        os.system(f"sed -i 's/ \+/,/g' {cartella_output_tmp}/{file_grib}_{nome_file_output}.txt")
        os.system(f"sed -i 's/Latitude/,Latitude/g' {cartella_output_tmp}/{file_grib}_{nome_file_output}.txt")
        df_file_grib = pd.read_csv(f'{cartella_output_tmp}/{file_grib}_{nome_file_output}.txt', usecols=[1, 2, 3])
        
        if 'Latitude' in df_file_grib['Latitude'].tolist():
            df_file_grib = df_file_grib.iloc[:df_file_grib.index[df_file_grib['Latitude'] == 'Latitude'].tolist()[0],:].astype(float)
        
        log_ciclo_for([['tp', ['tp']], [data, list(lista_date)], [file_grib, lista_file_grib]])

        for stazione in df_coordinate.index:
            
            cartella_output_variabile = f'{cartella_output_modello}/{stazione}/tp'
            os.makedirs(cartella_output_variabile, exist_ok=True)
            
            if os.path.exists(f'{cartella_output_variabile}/{nome_file_output}.csv'):
                print(f'Il file {nome_file_output}.csv della variabile tp esiste già in {cartella_output_variabile}. Continuo.')
                del dict_stazioni[stazione]
                continue
    
            for lettera in ['A', 'B', 'C', 'D']:
            
                lat_punto = df_coordinate.loc[stazione, f'lat_{lettera}']
                lon_punto = df_coordinate.loc[stazione, f'lon_{lettera}'] - 360
    
                dict_stazioni[stazione].loc[indice_tempo, f'tp_{lettera}'] = df_file_grib[(df_file_grib['Latitude'] == lat_punto) & (df_file_grib['Longitude'] == lon_punto)]['Value'].iloc[0]
        
    for stazione in list(dict_stazioni.keys()):
        cartella_output_stazione = f'{cartella_output}/{regione}/{modello}/{stazione}'
        os.makedirs(cartella_output_stazione, exist_ok=True)
    
        dict_stazioni[stazione].to_csv(f'{cartella_output_stazione}/tp/{nome_file_output}.csv', index=True, header=True, mode='w', na_rep=np.nan)
    
    print()

# TODO appena estratto tutta la tp devo calcolare la tp3

print('\n\nDone')