'''
Descrizione:
    
    Studio dell'unicità dei punti estratti dai modelli ECMWF, BOLAM08, MOLOCH, MOLOCHsfc, GFS05 e GFS025
    
'''

import os
import pickle
import cartopy
import logging
import colorlog
import distinctipy

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from haversine import haversine
from cartopy.io.shapereader import Reader
from cartopy.feature import ShapelyFeature

log_colors = {
    'DEBUG': 'white',
    'INFO': 'green',
    'WARNING': 'yellow',
    'ERROR': 'red',
    'CRITICAL': 'purple',
}

formatter = colorlog.ColoredFormatter('\n%(log_color)s[%(levelname)s] %(asctime)s - %(message)s',
                                      log_colors=log_colors,
                                      datefmt='%Y-%m-%d %H:%M:%S')

handler = logging.StreamHandler()
logger = colorlog.getLogger('bot_logger')
handler.setFormatter(formatter)
logger.setLevel(logging.DEBUG)
logger.addHandler(handler)

plt.rc('font', family='Helvetica', weight='normal', size=8)

#%%
shapefile_regioni = '/home/daniele/Documenti/NCL/Mark1/Shapefiles/GADM_Italy/gadm36_ITA_shp/gadm36_ITA_1.shp'

cartella_lavoro = '/home/daniele/ARPAL/Pioggia_AIxtreme'
cartella_output = '/media/daniele/Caradhras/Estrazioni_AIxtreme'
# cartella_output = '/home/daniele/ARPAL/Pioggia_AIxtreme/Estrazioni_AIxtreme'
regione         = 'Liguria'
modello         = 'ECMWF'

cartella_csv_stazioni = f'/home/daniele/ARPAL/Dati_progetto_ARPAL_Mazzino/{regione}/Dati_postprocessati'

df_coordinate = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_{regione}.csv', index_col=0)

# Prendo una data a caso, sperando che tutti i modelli l'abbiano
data = pd.to_datetime('2022-01-03 00:00:00')

if modello == 'ECMWF':
    cartella_HD = '/media/daniele/Moria/ECMWF'
    # cartella_HD = '/mnt/ARC_STORICO/ECMWF'
    cartella_file_grib = f'{cartella_HD}/{data.year}/{data.month:02d}/{data.day:02d}'
    file_grib = 'ecmf_0.1_2022010300_181x161_2_20_34_50_undef_undef.grb'
    ds = xr.open_mfdataset(f'{cartella_file_grib}/{file_grib}', engine='pynio')
    
    np_latitudini = ds['g0_lat_1'].values
    np_longitudini = ds['g0_lon_2'].values
    
elif modello == 'BOLAM08':
    cartella_HD = '/mnt/ARC_STORICO/BOLAM'
    # cartella_HD = '/media/daniele/Caradhras/BOLAM'
    cartella_file_grib = f'{cartella_HD}/{data.year}/{data.month:02d}/{data.day:02d}'
    file_grib = 'bo08_2022010300.grib2'
    ds = xr.open_mfdataset(f'{cartella_file_grib}/{file_grib}', engine='pynio')

    np_latitudini = ds['gridlat_0'].values
    np_longitudini = ds['gridlon_0'].values

elif modello == 'MOLOCHsfc':
    cartella_HD = '/media/daniele/Caradhras/MOLOCH'
    cartella_file_grib = f'{cartella_HD}/{data.year}/{data.month:02d}/{data.day:02d}'
    file_grib = 'molita15sfc_2022010300.grib2'
    ds = xr.open_mfdataset(f'{cartella_file_grib}/{file_grib}', engine='pynio')

    np_latitudini = ds['gridlat_0'].values
    np_longitudini = ds['gridlon_0'].values

elif modello == 'MOLOCH':
    cartella_HD = '/media/daniele/Caradhras/MOLOCH'
    cartella_file_grib = f'{cartella_HD}/{data.year}/{data.month:02d}/{data.day:02d}'
    file_grib = 'molita15_2022010300.grib2'
    ds = xr.open_mfdataset(f'{cartella_file_grib}/{file_grib}', engine='pynio')

    np_latitudini = ds['gridlat_0'].values
    np_longitudini = ds['gridlon_0'].values

elif modello == 'GFS05':
    # TODO
    pass

elif modello == 'GFS025':
    cartella_HD = '/media/daniele/Caradhras/GFS025_FraFerra'
    cartella_file_grib = f'{cartella_HD}/{data.year}{data.month:02d}{data.day:02d}'
    # file_grib = 'GRIBFILE.AAB'
    file_grib = 'GRIBFILEAAB.grib'
    ds = xr.open_mfdataset(f'{cartella_file_grib}/{file_grib}', engine='pynio')

    np_latitudini = ds['lat_0'].values
    np_longitudini = ds['lon_0'].values

colonne_quattro_punti = ['Latitude', 'Longitude',
                         'lat_A', 'lon_A', 'indice_lat_A', 'indice_lon_A',
                         'lat_B', 'lon_B', 'indice_lat_B', 'indice_lon_B',
                         'lat_C', 'lon_C', 'indice_lat_C', 'indice_lon_C',
                         'lat_D', 'lon_D', 'indice_lat_D', 'indice_lon_D',
                         'dist_km_A', 'dist_km_B', 'dist_km_C', 'dist_km_D']
    
df_coordinate_dei_quattro_punti_vicini = pd.DataFrame(np.nan, index=df_coordinate.index, columns=colonne_quattro_punti)

#%% Trovo i punti più vicini
if os.path.exists(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{modello}.csv'):
    logger.info(f'df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{modello}.csv esiste gia in {cartella_lavoro}. Continuo.')
    df_coordinate_dei_quattro_punti_vicini = pd.read_csv(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{modello}.csv', index_col=0)

else:
    for stazione in df_coordinate.index:
        
        lat_stazione = df_coordinate.loc[stazione, 'Latitude']
        lon_stazione = df_coordinate.loc[stazione, 'Longitude']
        print(f'\nLatitude e longitudine della stazione {stazione} [{list(df_coordinate.index).index(stazione)+1}/{len(df_coordinate)}]: {lat_stazione}, {lon_stazione}\n')
        
        df_dist = pd.DataFrame()
        
        if modello in ['ECMWF', 'GFS025', 'GFS05']:
            for np_lat in np_latitudini:
                for np_lon in np_longitudini:
                    
                    if modello in ['GFS05', 'GFS025']:
                        dist = haversine((lat_stazione, lon_stazione), (np_lat, np_lon-360)) # in km
                    elif modello == 'ECMWF':
                        dist = haversine((lat_stazione, lon_stazione), (np_lat, np_lon)) # in km
    
                    df_tmp = pd.DataFrame.from_dict({'lat':[np_lat], 'lon':[np_lon], 'dist':[dist]})
                    df_dist = pd.concat([df_dist, df_tmp], axis=0)
    
        elif modello in ['BOLAM08', 'MOLOCH', 'MOLOCHsfc']:
            np_distanze = (np.abs(np_longitudini - lon_stazione) + np.abs(np_latitudini - lat_stazione))
            indici_dist_minime = np.where(np_distanze == np.min(np_distanze))
            
            # estraggo dei piccoli array
            np_lat_intorno_punto_A = np_latitudini[indici_dist_minime[0][0]-3:indici_dist_minime[0][0]+4, indici_dist_minime[1][0]-3:indici_dist_minime[1][0]+4]
            np_lon_intorno_punto_A = np_longitudini[indici_dist_minime[0][0]-3:indici_dist_minime[0][0]+4, indici_dist_minime[1][0]-3:indici_dist_minime[1][0]+4]
            
            for np_lat, np_lon in zip(np_lat_intorno_punto_A, np_lon_intorno_punto_A):
                for i_np_lat, i_np_lon in zip(np_lat, np_lon):
                    dist = haversine((lat_stazione, lon_stazione), (i_np_lat, i_np_lon)) # in km
                    
                    df_tmp = pd.DataFrame.from_dict({'lat':[i_np_lat], 'lon':[i_np_lon], 'dist':[dist]})
                    df_dist = pd.concat([df_dist, df_tmp], axis=0)
            
        df_dist = df_dist.sort_values('dist')
            
        ### Punto più vicino (A)
        lat_punto_A = df_dist['lat'].iloc[0]
        lon_punto_A = df_dist['lon'].iloc[0]
        dist_punto_A = df_dist['dist'].iloc[0]
        if modello in ['ECMWF', 'GFS025', 'GFS05']:
            indice_lat_punto_A = np.where(np_latitudini == lat_punto_A)[0][0]
            indice_lon_punto_A = np.where(np_longitudini == lon_punto_A)[0][0]
            print(f'Latitude, longitudine e distanza del punto A:  {lat_punto_A} [ind. {indice_lat_punto_A}], {lon_punto_A} [ind. {indice_lon_punto_A}], {dist_punto_A} km')
        
        elif modello in ['BOLAM08', 'MOLOCH', 'MOLOCHsfc']:
            indici_punto_A = f'{np.where(np_longitudini == lon_punto_A)[0][0]}_{np.where(np_longitudini == lon_punto_A)[1][0]}'
            print(f'Latitude, longitudine e distanza del punto A:  {lat_punto_A} [ind. {indici_punto_A}], {lon_punto_A} [ind. {indici_punto_A}], {dist_punto_A} km')
    
        # Secondo più vicino (B)
        lat_punto_B = df_dist['lat'].iloc[1]
        lon_punto_B = df_dist['lon'].iloc[1]
        dist_punto_B = df_dist['dist'].iloc[1]
        if modello in ['ECMWF', 'GFS025', 'GFS05']:
            indice_lat_punto_B = np.where(np_latitudini == lat_punto_B)[0][0]
            indice_lon_punto_B = np.where(np_longitudini == lon_punto_B)[0][0]
            print(f'Latitude, longitudine e distanza del punto B:  {lat_punto_B} [ind. {indice_lat_punto_B}], {lon_punto_B} [ind. {indice_lon_punto_B}], {dist_punto_B} km')
        
        elif modello in ['BOLAM08', 'MOLOCH', 'MOLOCHsfc']:
            indici_punto_B = f'{np.where(np_longitudini == lon_punto_B)[0][0]}_{np.where(np_longitudini == lon_punto_B)[1][0]}'
            print(f'Latitude, longitudine e distanza del punto B:  {lat_punto_B} [ind. {indici_punto_B}], {lon_punto_B} [ind. {indici_punto_B}], {dist_punto_B} km')
    
        # Terzo più vicino (C)
        lat_punto_C = df_dist['lat'].iloc[2]
        lon_punto_C = df_dist['lon'].iloc[2]
        dist_punto_C = df_dist['dist'].iloc[2]
        if modello in ['ECMWF', 'GFS025', 'GFS05']:
            indice_lat_punto_C = np.where(np_latitudini == lat_punto_C)[0][0]
            indice_lon_punto_C = np.where(np_longitudini == lon_punto_C)[0][0]
            print(f'Latitude, longitudine e distanza del punto C:  {lat_punto_C} [ind. {indice_lat_punto_C}], {lon_punto_C} [ind. {indice_lon_punto_C}], {dist_punto_C} km')
        
        elif modello in ['BOLAM08', 'MOLOCH', 'MOLOCHsfc']:
            indici_punto_C = f'{np.where(np_longitudini == lon_punto_C)[0][0]}_{np.where(np_longitudini == lon_punto_C)[1][0]}'
            print(f'Latitude, longitudine e distanza del punto C:  {lat_punto_C} [ind. {indici_punto_C}], {lon_punto_C} [ind. {indici_punto_C}], {dist_punto_C} km')
    
        # Quarto più vicino (D)
        lat_punto_D = df_dist['lat'].iloc[3]
        lon_punto_D = df_dist['lon'].iloc[3]
        dist_punto_D = df_dist['dist'].iloc[3]
        if modello in ['ECMWF', 'GFS025', 'GFS05']:
            indice_lat_punto_D = np.where(np_latitudini == lat_punto_D)[0][0]
            indice_lon_punto_D = np.where(np_longitudini == lon_punto_D)[0][0]
            print(f'Latitude, longitudine e distanza del punto D:  {lat_punto_D} [ind. {indice_lat_punto_D}], {lon_punto_D} [ind. {indice_lon_punto_D}], {dist_punto_D} km')
        
        elif modello in ['BOLAM08', 'MOLOCH', 'MOLOCHsfc']:
            indici_punto_D = f'{np.where(np_longitudini == lon_punto_D)[0][0]}_{np.where(np_longitudini == lon_punto_D)[1][0]}'
            print(f'Latitude, longitudine e distanza del punto D:  {lat_punto_D} [ind. {indici_punto_D}], {lon_punto_D} [ind. {indici_punto_D}], {dist_punto_D} km')
    
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'Latitude'] = lat_stazione
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'Longitude'] = lon_stazione
        
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'lat_A'] = lat_punto_A
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'lon_A'] = lon_punto_A
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'dist_km_A'] = dist_punto_A
        
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'lat_B'] = lat_punto_B
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'lon_B'] = lon_punto_B
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'dist_km_B'] = dist_punto_B
        
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'lat_C'] = lat_punto_C
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'lon_C'] = lon_punto_C
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'dist_km_C'] = dist_punto_C
    
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'lat_D'] = lat_punto_D
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'lon_D'] = lon_punto_D
        df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'dist_km_D'] = dist_punto_D

        if modello in ['ECMWF', 'GFS025', 'GFS05']:
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lat_A'] = indice_lat_punto_A
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lon_A'] = indice_lon_punto_A
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lat_B'] = indice_lat_punto_B
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lon_B'] = indice_lon_punto_B
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lat_C'] = indice_lat_punto_C
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lon_C'] = indice_lon_punto_C
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lat_D'] = indice_lat_punto_D
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lon_D'] = indice_lon_punto_D
        
        elif modello in ['BOLAM08', 'MOLOCH', 'MOLOCHsfc']:
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lat_A'] = indici_punto_A
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lon_A'] = indici_punto_A
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lat_B'] = indici_punto_B
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lon_B'] = indici_punto_B
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lat_C'] = indici_punto_C
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lon_C'] = indici_punto_C
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lat_D'] = indici_punto_D
            df_coordinate_dei_quattro_punti_vicini.loc[stazione, 'indice_lon_D'] = indici_punto_D
            
    df_coordinate_dei_quattro_punti_vicini.to_csv(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{modello}.csv', mode='w', header=True, index=True, na_rep=np.nan)

#%% Trovo solo le quartine uniche per il file specifico del modello
logger.info(f'Modello {modello}\n')
df_punti_unici = df_coordinate_dei_quattro_punti_vicini.drop_duplicates(subset=['lat_A', 'lon_A', 'lat_B', 'lon_B', 'lat_C', 'lon_C', 'lat_D', 'lon_D'])
dict_punti_unici = {x: [] for x in df_punti_unici.index}

if os.path.exists(f'{cartella_lavoro}/lista_df_riassunto_quartine_uniche_modello_{modello}.pkl'):
    logger.info(f'{cartella_lavoro}/lista_df_riassunto_quartine_uniche_modello_{modello}.pkl esiste già.')
    
else:
    for i in df_punti_unici.index:
        print(f'\nCerco i punti uguali a {i}')
        
        for j in df_coordinate_dei_quattro_punti_vicini.index:
            if i == j:
                continue
            
            else:
                lista_condizioni = [
                    df_punti_unici.loc[i, 'lat_A'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lat_A'],
                    df_punti_unici.loc[i, 'lon_A'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lon_A'],
                    df_punti_unici.loc[i, 'lat_B'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lat_B'],
                    df_punti_unici.loc[i, 'lon_B'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lon_B'],
                    df_punti_unici.loc[i, 'lat_C'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lat_C'],
                    df_punti_unici.loc[i, 'lon_C'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lon_C'],
                    df_punti_unici.loc[i, 'lat_D'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lat_D'],
                    df_punti_unici.loc[i, 'lon_D'] == df_coordinate_dei_quattro_punti_vicini.loc[j, 'lon_D'],
                    ]
                
                if all(lista_condizioni):
                    print(f'- La stazione {j} ha gli stessi punti del modello {modello} di {i}')
                    dict_punti_unici[i].append(j)
                    
    lista_df_riassunto_quartine_uniche = [df_coordinate_dei_quattro_punti_vicini.loc[[x]+dict_punti_unici[x]] for x in df_punti_unici.index]
    
    with open(f'{cartella_lavoro}/lista_df_riassunto_quartine_uniche_modello_{modello}.pkl', 'wb') as f:
        pickle.dump(lista_df_riassunto_quartine_uniche, f)

#%% Plot per capire meglio

ax = plt.axes(projection=cartopy.crs.PlateCarree())
ax.set_extent([7.2, 10.3, 43.6, 45]) # Liguria
shape_regioni = ShapelyFeature(Reader(shapefile_regioni).geometries(), cartopy.crs.PlateCarree(), facecolor='none', lw=0.75)
ax.add_feature(shape_regioni)

if modello in ['ECMWF', 'GFS025', 'GFS05']:
    mesh_lon, mesh_lat = np.meshgrid(np_longitudini, np_latitudini)
    for i, j in zip(mesh_lon, mesh_lat):
        if 'GFS' in modello:
            plt.scatter(i-360, j, marker='o', color='tab:blue', s=10)
        else:
            plt.scatter(i, j, marker='o', color='tab:blue', s=10)

elif modello in ['BOLAM08', 'MOLOCH', 'MOLOCHsfc']:
    if modello == 'MOLOCHsfc':
        s = 0.75
        m = '.'
    elif modello == 'MOLOCH':
        s = 5
        m = '.'
    elif modello == 'BOLAM08':
        s = 5
        m = 'o'
    
    for i, j in zip(np_longitudini, np_latitudini):
        plt.scatter(i, j, marker=m, color='tab:blue', s=s)

# # colori = distinctipy.get_colors(len(lista_riassunto))
# colori = ['tab:orange'] * len(lista_riassunto)
# for df_punti, colore in zip(lista_riassunto, colori):
#     df = df_coordinate.loc[df_punti.index]
#     plt.scatter(df['Longitude'], df['Latitude'], color=colore, s=1, marker='D')
# plt.title(modello)
# plt.savefig(f'{cartella_lavoro}/griglia_{modello}.png', dpi=600, format='png', bbox_inches='tight')

for i in lista_df_riassunto_quartine_uniche:
    df = df_coordinate.loc[i.index]
    
    if i.shape[0] == 1:
        plt.scatter(df['Longitude'], df['Latitude'], color='tab:green', s=1, marker='D')
    else:
        plt.scatter(df['Longitude'], df['Latitude'], color='tab:orange', s=1, marker='D')

plt.title(f'{modello} - green(orange): Stazioni senza(con) doppioni')

plt.savefig(f'{cartella_lavoro}/griglia_{modello}_con_senza_doppioni.png', dpi=600, format='png', bbox_inches='tight')
plt.show()
plt.close()

#%% Cella aggiunta successivamente [23 marzo 2024]
'''
Fin qui ho estratto le informazioni geografiche che mi servivano per ogni punto stazione usando ogni modello
che avevo a disposizione. Il problema da qui in poi è capire quali stazioni usare, visto che non è permesso
che 4 punti del modello, associati ad una stazione, abbiano osservati diversi, bisogna decidere quali stazioni tenere.

Il modello con più casi di questo tipo è GFS025 perché ha una griglia molto coarse; anche BOLAM08 e ECMWF hanno dei casi
di doppioni ma sono talmente pochi che si potrebbero eliminare del tutto quelle stazioni ed escluderle dall'analisi.

È vero anche che ad ogni stazione, visto che stiamo usando 3 modelli, sono associati non 4 punti, ma 3x4=12 punti.
Non avevo approfondito questo aspetto. Se è così, allora, il problema dei doppioni praticamente scompare. Per vedere
quanto è ininfluente devo trovare i doppioni di un dataframe composto da tutti i modelli che voglio usare.

=========================
=========================
=========================

Problema che è sorto successivamente. Non è mica detto che io alleni il modello con sempre tutti e 3 i modelli.
Se questo capita allora cade il fatto che ad una stazione siano associati 3x4 punti. Adesso si aprono diversi scenari.

1. Uso 1 un modello -> in questo caso prendo solo le stazioni uniche relative a quel modello

2. Uso 2 modelli    -> prendo le stazioni che hanno 2x4 punti unici. Ci sono diverse combinazioni.

3. Uso 3 modelli    -> prendo le stazioni che hanno 3*4 punti unici

'''

combinazioni = [
    ['ECMWF'],
    ['GFS025'],
    ['BOLAM08'],
    ['ECMWF', 'GFS025'],
    ['ECMWF', 'BOLAM08'],
    ['BOLAM08', 'GFS025'],
    ['ECMWF', 'BOLAM08', 'GFS025']    
    ]

for combo in combinazioni:
    df_coordinate_dei_quattro_punti_vicini_unici_combinazione = pd.DataFrame()
    
    for m in combo:
        df = pd.read_csv(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{m}.csv', index_col=0)
        df.columns = [f'{x}_{m}' for x in df.columns]
        df = df[[f'lat_A_{m}', f'lon_A_{m}', f'lat_B_{m}', f'lon_B_{m}', f'lat_C_{m}', f'lon_C_{m}', f'lat_D_{m}', f'lon_D_{m}']]
        df_coordinate_dei_quattro_punti_vicini_unici_combinazione = pd.concat([df_coordinate_dei_quattro_punti_vicini_unici_combinazione, df], axis=1)

    df_coordinate_dei_quattro_punti_vicini_unici_combinazione = df_coordinate_dei_quattro_punti_vicini_unici_combinazione.drop_duplicates()

    if len(combo) == 1:
        pass
    else:
        m = '_'.join(combo)

    print(combo, len(df), len(df_coordinate_dei_quattro_punti_vicini_unici_combinazione))
    
    nome_salvataggio = f'df_coordinate_dei_quattro_punti_vicini_unici_combinazione_regione_{regione}_modello_{m}.csv'
    df_coordinate_dei_quattro_punti_vicini_unici_combinazione.to_csv(f'{cartella_lavoro}/{nome_salvataggio}', index=True, header=True, mode='w', na_rep=np.nan)

# %%


nomi_modelli = ['ECMWF', 'BOLAM08', 'GFS025']
df_coordinate_dei_quattro_punti_vicini_modelli = pd.DataFrame()

for m in nomi_modelli:
    df = pd.read_csv(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_{m}.csv', index_col=0)
    df = df[['lat_A', 'lon_A', 'lat_B', 'lon_B', 'lat_C', 'lon_C', 'lat_D', 'lon_D']]
    df.columns = [f'{x}_{m}' for x in df.columns]
    df_coordinate_dei_quattro_punti_vicini_modelli = pd.concat([df_coordinate_dei_quattro_punti_vicini_modelli, df], axis=1)

# !!! Non devo semplicemente togliere i duplicati: devo togliere tutte le righe che hanno almeno un doppione

# Intanto trovo i duplicati
df_stazioni_uniche_con_m_modelli = df_coordinate_dei_quattro_punti_vicini_modelli.drop_duplicates()

stazioni_che_sono_comuni_con_m_modelli = []
for i in df_coordinate_dei_quattro_punti_vicini_modelli.index:
    if i not in df_stazioni_uniche_con_m_modelli.index:
        stazioni_che_sono_comuni_con_m_modelli.append(i)
        
print(stazioni_che_sono_comuni_con_m_modelli)

# Dei duplicati trovo le "copie" ancora presenti nel dataset
stazioni_ancora_da_togliere = []
for i in stazioni_che_sono_comuni_con_m_modelli:
    df_i = df_coordinate_dei_quattro_punti_vicini_modelli.loc[i]
    
    for j in df_coordinate_dei_quattro_punti_vicini_modelli.index:
        if j == i:
            continue
        else:
            df_j = df_coordinate_dei_quattro_punti_vicini_modelli.loc[j]
        
        if all(df_i.values == df_j.values):
            logger.warning(f'{i} ha come doppione {j}')
            stazioni_ancora_da_togliere.append(j)

df_coordinate_dei_quattro_punti_vicini_modelli = df_coordinate_dei_quattro_punti_vicini_modelli.drop(stazioni_ancora_da_togliere + stazioni_che_sono_comuni_con_m_modelli)

'''
Alla fine sono 6 le stazioni che sono davvero inutilizzabili -> ['SLPSS', 'SMACC', 'XXMIG'] + ['SARAA', 'CFUNZ', 'MMAUR']. Le elimino e buona notte.
'''

# Dove sono?
ax = plt.axes(projection=cartopy.crs.PlateCarree())
ax.set_extent([7.2, 10.3, 43.6, 45]) # Liguria
shape_regioni = ShapelyFeature(Reader(shapefile_regioni).geometries(), cartopy.crs.PlateCarree(), facecolor='none', lw=0.75)
ax.add_feature(shape_regioni)

colori = distinctipy.get_colors(len(stazioni_ancora_da_togliere + stazioni_che_sono_comuni_con_m_modelli))
for i, colore in zip(stazioni_ancora_da_togliere + stazioni_che_sono_comuni_con_m_modelli, colori):
    df = df_coordinate.loc[i]
    plt.scatter(df['Longitude'], df['Latitude'], color=colore, s=10, marker='D')

plt.show()
plt.close()

df_coordinate_dei_quattro_punti_vicini_modelli.to_csv(f'{cartella_lavoro}/df_stazioni_uniche_con_m_modelli_{regione}.csv', mode='w', header=True, index=True, na_rep=np.nan)

#%% Plot singoli
'''
Poco utile. Adesso non mi serve più vedere tutto singolarmente.
'''

# cartella_output_plot_singoli = f'{cartella_output}/{regione}/plot_singoli_stazioni+punti_griglia_modello_{modello}'
# os.makedirs(cartella_output_plot_singoli)

# # colori = distinctipy.get_colors(len(lista_riassunto))
# colori = ['tab:orange'] * len(lista_riassunto)
# for df_punti, colore in zip(lista_riassunto, colori):
#     ax = plt.axes(projection=cartopy.crs.PlateCarree())
#     ax.set_extent([7.2, 10.3, 43.6, 45]) # Liguria
#     shape_regioni = ShapelyFeature(Reader(shapefile_regioni).geometries(), cartopy.crs.PlateCarree(), facecolor='none', lw=0.75)
#     ax.add_feature(shape_regioni)
    
#     df = df_coordinate.loc[df_punti.index]
#     plt.scatter(df['Longitude'], df['Latitude'], color=colore, s=3, marker='D')

#     if 'GFS' in modello:
#         plt.scatter(df_punti['lon_A']-360, df_punti['lat_A'], marker='o', color='tab:blue', s=10)
#         plt.scatter(df_punti['lon_B']-360, df_punti['lat_B'], marker='o', color='tab:blue', s=10)
#         plt.scatter(df_punti['lon_C']-360, df_punti['lat_C'], marker='o', color='tab:blue', s=10)
#         plt.scatter(df_punti['lon_D']-360, df_punti['lat_D'], marker='o', color='tab:blue', s=10)
        
#     else:
#         if modello == 'MOLOCHsfc':
#             s = 0.75
#             m = '.'
#         elif modello == 'MOLOCH':
#             s = 5
#             m = '.'
#         elif modello == 'BOLAM08':
#             s = 5
#             m = 'o'
#         elif modello == 'ECMWF':
#             s = 10
#             m = 'o'
            
#         plt.scatter(df_punti['lon_A'], df_punti['lat_A'], marker=m, color='tab:blue', s=s)
#         plt.scatter(df_punti['lon_B'], df_punti['lat_B'], marker=m, color='tab:blue', s=s)
#         plt.scatter(df_punti['lon_C'], df_punti['lat_C'], marker=m, color='tab:blue', s=s)
#         plt.scatter(df_punti['lon_D'], df_punti['lat_D'], marker=m, color='tab:blue', s=s)

#     plt.title(f'{modello} - Stazioni: {len(df_punti)}, {df_punti.index.tolist()}')
#     plt.savefig(f'{cartella_output_plot_singoli}/{df_punti.index.tolist()}.png', dpi=600, format='png', bbox_inches='tight')
    
#     plt.show()
#     plt.close()

#%%
### Solo alla fine, quando ho tutti i punti dei vari modelli, scelgo quali stazioni estrarre
### !!! Non includo il GFS05

'''
Dati i ragionamenti nelle cella "Cella aggiunta successivamente [23 marzo 2024]"
questo blocco non è più necessario.
'''

# lista_condizioni_modelli = [
#     os.path.exists(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_ECMWF.csv'),
#     os.path.exists(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_GFS025.csv'),
#     os.path.exists(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_BOLAM08.csv'),
#     os.path.exists(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_MOLOCH.csv'),
#     os.path.exists(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_MOLOCHsfc.csv')
#     ]

# if all(lista_condizioni_modelli):
#     print('Ok, possiamo procedere')
    
#     df_punti_ECMWF = pd.read_csv(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_ECMWF.csv', index_col=0)
#     df_punti_GFS025 = pd.read_csv(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_GFS025.csv', index_col=0)
#     df_punti_BOLAM08 = pd.read_csv(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_BOLAM08.csv', index_col=0)
#     df_punti_MOLOCH = pd.read_csv(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_MOLOCH.csv', index_col=0)
#     df_punti_MOLOCHsfc = pd.read_csv(f'{cartella_lavoro}/df_coordinate_dei_quattro_punti_vicini_regione_{regione}_modello_MOLOCHsfc.csv', index_col=0)
    
#     df_punti_unici_ECMWF = df_punti_ECMWF.drop_duplicates(subset=['lat_A', 'lon_A', 'lat_B', 'lon_B', 'lat_C', 'lon_C', 'lat_D', 'lon_D'])
#     df_punti_unici_GFS025 = df_punti_GFS025.drop_duplicates(subset=['lat_A', 'lon_A', 'lat_B', 'lon_B', 'lat_C', 'lon_C', 'lat_D', 'lon_D'])
#     df_punti_unici_BOLAM08 = df_punti_BOLAM08.drop_duplicates(subset=['lat_A', 'lon_A', 'lat_B', 'lon_B', 'lat_C', 'lon_C', 'lat_D', 'lon_D'])
#     df_punti_unici_MOLOCH = df_punti_MOLOCH.drop_duplicates(subset=['lat_A', 'lon_A', 'lat_B', 'lon_B', 'lat_C', 'lon_C', 'lat_D', 'lon_D'])
#     df_punti_unici_MOLOCHsfc = df_punti_MOLOCHsfc.drop_duplicates(subset=['lat_A', 'lon_A', 'lat_B', 'lon_B', 'lat_C', 'lon_C', 'lat_D', 'lon_D'])

#     print(f'Per ECMWF sono rimaste {len(df_punti_unici_ECMWF)} di {len(df_coordinate)} stazioni')
#     print(f'Per GFS025 sono rimaste {len(df_punti_unici_GFS025)} di {len(df_coordinate)} stazioni')
#     print(f'Per BOLAM08 sono rimaste {len(df_punti_unici_BOLAM08)} di {len(df_coordinate)} stazioni')
#     print(f'Per MOLOCH sono rimaste {len(df_punti_unici_MOLOCH)} di {len(df_coordinate)} stazioni')
#     print(f'Per MOLOCHsfc sono rimaste {len(df_punti_unici_MOLOCHsfc)} di {len(df_coordinate)} stazioni')

#     ### Devo basarmi sul GFS025 che è quello a più bassa risoluzione
    
#     # assert all(item in df_punti_unici_ECMWF.index for item in df_punti_unici_GFS025.index)
#     # for i in df_punti_unici_GFS025.index:
#     #     assert i in df_punti_unici_ECMWF.index

#     # Prendo le stazioni che compaiono len(lista_condizioni_modelli) volte
#     lista_stazioni_comuni = []
#     lista_tutte_le_stazioni_ripetute = list(df_punti_unici_ECMWF.index) + list(df_punti_unici_GFS025.index) + list(df_punti_unici_BOLAM08.index) + list(df_punti_unici_MOLOCH.index) + list(df_punti_unici_MOLOCHsfc.index) 

#     for i in lista_tutte_le_stazioni_ripetute:
#         if lista_tutte_le_stazioni_ripetute.count(i) == 5 and not i in lista_stazioni_comuni:
#             lista_stazioni_comuni.append(i)
    
#     print(f'Le stazioni in comune sono {len(lista_stazioni_comuni)}')

#     df_coordinate_stazioni_da_estrarre = df_coordinate.loc[lista_stazioni_comuni]    

#     df_coordinate_stazioni_da_estrarre.to_csv(f'{cartella_lavoro}/df_coordinate_stazioni_da_estrarre_regione_{regione}.csv', mode='w', header=True, index=True, na_rep=np.nan)

#     # TODO devo segnarmi le stazioni che sono le stesse per le coordinate

print('\n\nDone')
