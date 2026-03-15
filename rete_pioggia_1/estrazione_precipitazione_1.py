
import os
import ast
import pickle
import configparser

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt

# rsync -ahvvuP --stats dcarnevale@linuxge.ge.infn.it:/project/meteo/DanieleC/Pioggia_AIxtreme/rete_pioggia/estrazione_precipitazione/Punti/Liguria/MOLOCH_sfc /media/daniele/Caradhras/Repository/rete_pioggia/estrazione_precipitazione/Punti/Liguria/.

cartella_repository = os.path.dirname(os.path.realpath('__file__')) # su Spyder funziona ma solo perchè ho impostato a mano la working directory
os.chdir(cartella_repository)

# cartella_Costruzione_dataset_AIxtreame = '../../ARPAL/Pioggia_AIxtreme'
# assert os.path.exists(cartella_Costruzione_dataset_AIxtreame), 'Modifica il path di \'cartella_Costruzione_dataset_AIxtreame\' in cima al file.'

from f_common import log_ciclo_for
from f_common import prendi_4_indici

config = configparser.ConfigParser()
config.read('./config.ini')

# %%

print('\n=== estrazione_precipitazione.py ===\n')

regione             = config.get('COMMON', 'regione')
modello_da_estrarre = ast.literal_eval(config.get('ESTRAZIONI', 'modello_da_estrarre'))
estrai_campi        = config.getboolean('ESTRAZIONI', 'estrai_campi')
estrai_punti        = config.getboolean('ESTRAZIONI', 'estrai_punti')
crea_cumulate       = config.getboolean('ESTRAZIONI', 'crea_cumulate')
range_date          = pd.date_range('2020-01-01', '2023-12-31', freq='1D')
# df_coordinate       = pd.read_csv('../../ARPAL/Dati_progetto_ARPAL_Mazzino/Liguria/Dati_postprocessati/df_coordinate_Liguria.csv', index_col=0)
df_coordinate       = pd.read_csv('./estrazione_precipitazione/df_stazioni_NON_estratte_MOLOCH.csv', index_col=0)
lista_stazioni      = df_coordinate.index

cartella_estrazione_precipitazione = './estrazione_precipitazione'
print(f'\nCreata cartella {cartella_estrazione_precipitazione}\n')
os.makedirs(cartella_estrazione_precipitazione, exist_ok=True)

# %%
# ===
# ====== CAMPI

# TODO qualcosa non va con il bolam

cartella_estrazione_modello = f'{cartella_estrazione_precipitazione}/Campi/{regione}/{modello_da_estrarre}'
print(f'\nCreata cartella {cartella_estrazione_modello}\n')
os.makedirs(cartella_estrazione_modello, exist_ok=True)

if estrai_campi:
    for data in range_date:
        log_ciclo_for([[f'{modello_da_estrarre} · ', data, list(range_date)]])
    
        anno   = data.year
        mese   = f'{data.month:02d}'
        giorno = f'{data.day:02d}'
    
        cartella_estrazione_modello_data = f'{cartella_estrazione_modello}/{str(data).split()[0]}'
        print(f'\nCreata cartella {cartella_estrazione_modello_data}\n')
        os.makedirs(cartella_estrazione_modello_data, exist_ok=True)
    
        if modello_da_estrarre == 'ECMWF':
            
            print(cartella_estrazione_modello_data, '----', len(os.listdir(cartella_estrazione_modello_data)))
            continue
            
            if len(os.listdir(cartella_estrazione_modello_data)) in [16 + 1, 49 + 1]: # + 1 perché mi serve anche l'istante successivo alle +48
                print(f' ! I dati in {cartella_estrazione_modello_data} sono già stati tutti estratti. Continuo.')
                continue
    
            percorso_file = f'/mnt/ARC_STORICO/ECMWF/{anno}/{mese}/{giorno}/ecmf_0.1_{anno}{mese}{giorno}00_181x161_2_20_34_50_undef_undef.grb'
            
            ds = xr.open_dataset(percorso_file,
                                 engine='cfgrib',
                                 indexpath=f"/tmp/{percorso_file.split('/')[-1]}.idx",
                                 filter_by_keys={'typeOfLevel': 'surface', 'dataType': 'fc', 'shortName': 'tp'})
            
            units = ds['tp'].attrs['units'] # 'm'
            step_ore = ds['step'] / np.timedelta64(1, 'h') # è a 3 ore fino a 2021-01-14, poi diventa a 1 ora
    
            if not os.path.exists(f'{cartella_estrazione_precipitazione}/df_mesh_lat_{modello_da_estrarre}.csv') and not os.path.exists(f'{cartella_estrazione_precipitazione}/df_mesh_lon_{modello_da_estrarre}.csv'):
                lat = ds['latitude'].values
                lon = ds['longitude'].values
                # pickle.dump({'lat': lat, 'lon': lon}, open(f'{cartella_estrazione_modello_data}/dict_lat_lon_{modello_da_estrarre}.pkl', 'wb'))
                mesh_lat, mesh_lon = np.meshgrid(lat, lon, indexing='ij')
                pd.DataFrame(mesh_lat).to_csv(f'{cartella_estrazione_precipitazione}/df_mesh_lat_{modello_da_estrarre}.csv', mode='w')
                pd.DataFrame(mesh_lon).to_csv(f'{cartella_estrazione_precipitazione}/df_mesh_lon_{modello_da_estrarre}.csv', mode='w')
    
            tp = ds['tp'].values # si cumula ad ogni istante
    
            for i, flt in enumerate(step_ore.values): # vado da +3 a +51 a passi di 3 o da +0 a +49 a passi di 1
                df_tp_flt = pd.DataFrame(tp[i])
                df_tp_flt.to_csv(f'{cartella_estrazione_modello_data}/+{int(flt):02d}_00_00.csv', index=True, header=True, mode='w', na_rep=np.nan)
                if flt in [51.0, 49.0]: # 51.0 se è a 3 ore, 49.0 se è a 1 ora
                    break
                
            ''' test
            file = '/mnt/ARC_STORICO/ECMWF/2020/10/10/ecmf_0.1_2020101000_181x161_2_20_34_50_undef_undef.grb'
    
            ds = xr.open_dataset(file,
                             engine='cfgrib',
                             indexpath=f"/tmp/{file.split('/')[-1]}.idx",
                             filter_by_keys={'typeOfLevel': 'surface', 'dataType': 'fc'})
    
            step = ds['step']
            step_ore = step / np.timedelta64(1, 'h') # è comunque a 3 ore
    
            lat = ds['latitude'].values
            lon = ds['longitude'].values
    
            print(ds['tp'].attrs)
            tp = ds['tp'].values # si cumula ad ogni istante
    
            for i in range(len(step)):
            plt.imshow(tp[i])
            plt.show()
            plt.close()
            '''
    
        elif modello_da_estrarre == 'MOLOCH_sfc':
        
            if len(os.listdir(cartella_estrazione_modello_data)) == 49:
                print(f' ! I dati in {cartella_estrazione_modello_data} sono già stati tutti estratti. Continuo.')
                continue
            
            percorso_file = f'/mnt/ARC_STORICO/BOLAM/{anno}/{mese}/{giorno}/molita15sfc_{anno}{mese}{giorno}00.grib2'
            
            ds = xr.open_dataset(percorso_file,
                                 engine='cfgrib',
                                 indexpath=f"/tmp/{percorso_file.split('/')[-1]}.idx",
                                 filter_by_keys={'stepType': 'accum'})
            
            units = ds['unknown'].attrs['units'] # 'unknown' ma sarà 'kg m**-2'
            step_ore = ds['step'] / np.timedelta64(1, 'h') # è a 1 ora
        
            if not os.path.exists(f'{cartella_estrazione_precipitazione}/df_mesh_lat_{modello_da_estrarre}.csv') and not os.path.exists(f'{cartella_estrazione_precipitazione}/df_mesh_lon_{modello_da_estrarre}.csv'):
                lat = ds['latitude'].values
                lon = ds['longitude'].values
                # pickle.dump({'lat': lat, 'lon': lon}, open(f'{cartella_estrazione_modello_data}/dict_lat_lon_{modello_da_estrarre}.pkl', 'wb'))
                # mesh_lat, mesh_lon = np.meshgrid(lat, lon, indexing='ij') # non serve qui
                pd.DataFrame(np.rot90(lat.T, 1)).to_csv(f'{cartella_estrazione_precipitazione}/df_mesh_lat_{modello_da_estrarre}.csv', mode='w')
                pd.DataFrame(np.rot90(lon.T, 1)).to_csv(f'{cartella_estrazione_precipitazione}/df_mesh_lon_{modello_da_estrarre}.csv', mode='w')
        
            tp = ds['unknown'].values # NON si cumula ad ogni istante
        
            for i, flt in enumerate(step_ore.values): # tutti, da +0 a +48
                df_tp_flt = pd.DataFrame(np.rot90(tp[i].T, 1))
                df_tp_flt.to_csv(f'{cartella_estrazione_modello_data}/+{int(flt):02d}_00_00.csv', index=True, header=True, mode='w', na_rep=np.nan)
        
        ''' test
        file = '/mnt/ARC_STORICO/BOLAM/2020/10/10/molita15sfc_2020101000.grib2'
        
        ds = xr.open_dataset(file,
                             engine='cfgrib',
                             indexpath=f"/tmp/{file.split('/')[-1]}.idx",
                             filter_by_keys={'stepType': 'accum'})
        
        step = ds['step']
        step_ore = step / np.timedelta64(1, 'h') # è a 1 ora
        
        lat = ds['latitude'].values
        lon = ds['longitude'].values
        
        tp = ds['unknown'].values # NON si cumula ad ogni istante
        
        for i in range(len(step)):
            plt.imshow(np.rot90(tp[i].T, 1))
            plt.show()
            plt.close()
        '''
    
        if modello_da_estrarre == 'BOLAM':
            
            if len(os.listdir(cartella_estrazione_modello_data)) == 17:
                print(f' ! I dati in {cartella_estrazione_modello_data} sono già stati tutti estratti. Continuo.')
                continue
            
            # percorso_file = f'/mnt/ARC_STORICO/BOLAM/{anno}/{mese}/{giorno}/bo08_{anno}{mese}{giorno}00.grib2'
            percorso_file = f'/media/daniele/Caradhras/BOLAM/{anno}/{mese}/{giorno}/bo08_{anno}{mese}{giorno}00.grib2'
            
            if not os.path.exists(percorso_file):
                print(f' ! Il file {percorso_file} non esiste. Continuo.')
                continue
            
            ds = xr.open_dataset(percorso_file,
                                 engine='cfgrib',
                                 indexpath=f"/tmp/{percorso_file.split('/')[-1]}.idx",
                                 filter_by_keys={'stepType': 'accum'})
            
            try:
                units = ds['unknown'].attrs['units'] # 'unknown' ma sarà 'kg m**-2'
            except KeyError:
                print(f'\n\n********************** Errore con istante {str(data)}***********************')
                continue
            step_ore = ds['step'] / np.timedelta64(1, 'h') # è a 3 ore
            
            if not os.path.exists(f'{cartella_estrazione_precipitazione}/df_mesh_lat_{modello_da_estrarre}.csv') and not os.path.exists(f'{cartella_estrazione_precipitazione}/df_mesh_lon_{modello_da_estrarre}.csv'):
                lat = ds['latitude'].values
                lon = ds['longitude'].values
                # pickle.dump({'lat': lat, 'lon': lon}, open(f'{cartella_estrazione_modello_data}/dict_lat_lon_{modello_da_estrarre}.pkl', 'wb'))
                # mesh_lat, mesh_lon = np.meshgrid(lat, lon, indexing='ij') # non serve qui
                pd.DataFrame(np.rot90(lat.T, 1)).to_csv(f'{cartella_estrazione_precipitazione}/df_mesh_lat_{modello_da_estrarre}.csv', mode='w')
                pd.DataFrame(np.rot90(lon.T, 1)).to_csv(f'{cartella_estrazione_precipitazione}/df_mesh_lon_{modello_da_estrarre}.csv', mode='w')
        
            tp = ds['unknown'].values # NON si cumula ad ogni istante
        
            for i, flt in enumerate(step_ore.values[0:17]): # vado da +0 a +48
                df_tp_flt = pd.DataFrame(np.rot90(tp[i].T, 1))
                df_tp_flt.to_csv(f'{cartella_estrazione_modello_data}/+{int(flt):02d}_00_00.csv', index=True, header=True, mode='w', na_rep=np.nan)
                
        ''' test
        file = '/mnt/ARC_STORICO/BOLAM/2020/10/10/bo08_2020101000.grib2'
        
        ds = xr.open_dataset(file,
                             engine='cfgrib',
                             indexpath=f"/tmp/{file.split('/')[-1]}.idx",
                             filter_by_keys={'stepType': 'accum'})
        
        step = ds['step']
        step_ore = step / np.timedelta64(1, 'h') # è comunque a 3 ore
        
        lat = ds['latitude'].values
        lon = ds['longitude'].values
        
        tp = ds['unknown'].values # NON si cumula ad ogni istante
        cp = ds['acpcp'].values # NON si cumula ad ogni istante
        
        for i in range(len(step)):
            plt.imshow(np.rot90(tp[i].T, 1))
            plt.title('tp')
            plt.show()
            plt.close()
        
            plt.imshow(np.rot90(cp[i].T, 1))
            plt.title('cp')
            plt.show()
            plt.close()
        
        '''

# %%
# ===
# ====== PUNTI

if estrai_punti:
    cartella_estrazione_modello = f'{cartella_estrazione_precipitazione}/Punti/{regione}/{modello_da_estrarre}'
    print(f'\nCreata cartella {cartella_estrazione_modello}\n')
    os.makedirs(cartella_estrazione_modello, exist_ok=True)
    
    df_mesh_lat = pd.read_csv(f'{cartella_estrazione_precipitazione}/df_mesh_lat_{modello_da_estrarre}.csv', index_col=0)
    df_mesh_lon = pd.read_csv(f'{cartella_estrazione_precipitazione}/df_mesh_lon_{modello_da_estrarre}.csv', index_col=0)
    
    if modello_da_estrarre == 'ECMWF':
        range_date_0_24  = pd.date_range(str(range_date[0]), str(range_date[-1] + pd.DateOffset(hours=24)), freq='3h')
        range_date_24_48 = pd.date_range(str(range_date[1]), str(range_date[-1] + pd.DateOffset(hours=48)), freq='3h')
    
        for s in lista_stazioni:
            if os.path.exists(f'{cartella_estrazione_modello}/df_0_24_{s}.csv') and os.path.exists(f'{cartella_estrazione_modello}/df_0_24_{s}.csv'):
                print(f' ! {cartella_estrazione_modello}/df_0_24_{s}.csv e {cartella_estrazione_modello}/df_24_48_{s}.csv già esistono. Continuo.')
                continue
            
            df_0_24  = pd.DataFrame(np.nan, index=range_date_0_24, columns=['A', 'B', 'C', 'D'])
            df_24_48 = pd.DataFrame(np.nan, index=range_date_24_48, columns=['A', 'B', 'C', 'D'])
    
            lat_s = df_coordinate.loc[s, 'Latitude']
            lon_s = df_coordinate.loc[s, 'Longitude']
    
            indici_A, indici_B, indici_C, indici_D = prendi_4_indici(lat_s, lon_s, df_mesh_lat, df_mesh_lon)
    
            for data in range_date:
                cartella_campi_estratti = f"{cartella_estrazione_precipitazione}/Campi/{regione}/{modello_da_estrarre}/{str(data).split()[0]}"
                
                if len(os.listdir(cartella_campi_estratti)) == 0:
                    print(f' ! La cartella {cartella_campi_estratti} non contiene un numero sufficiente di file. Continuo.')
                    continue
                
                # log_ciclo_for([[f'{modello_da_estrarre} · Stazione ', s, lista_stazioni], ['Data ', data, list(range_date)]])
                print(f'{modello_da_estrarre} · Stazione {s} - Data {str(data)}')
                
                for campo_estratto in sorted(os.listdir(cartella_campi_estratti)):
                    df_campo_estratto = pd.read_csv(f'{cartella_campi_estratti}/{campo_estratto}', index_col=0) * 1000 # m to mm
                    
                    valore_A = df_campo_estratto.iloc[indici_A].values[0][0]
                    valore_B = df_campo_estratto.iloc[indici_B].values[0][0]
                    valore_C = df_campo_estratto.iloc[indici_C].values[0][0]
                    valore_D = df_campo_estratto.iloc[indici_D].values[0][0]
                    
                    flt = int(campo_estratto.split('_')[0].split('+')[-1])
                    riga = data + pd.DateOffset(hours=flt)
                    
                    if flt in np.arange(25):
                        df_0_24.loc[riga, 'A'] = valore_A
                        df_0_24.loc[riga, 'B'] = valore_B
                        df_0_24.loc[riga, 'C'] = valore_C
                        df_0_24.loc[riga, 'D'] = valore_D
                    
                    elif flt in np.arange(25, 49):
                        df_24_48.loc[riga, 'A'] = valore_A
                        df_24_48.loc[riga, 'B'] = valore_B
                        df_24_48.loc[riga, 'C'] = valore_C
                        df_24_48.loc[riga, 'D'] = valore_D
                    
            df_0_24.to_csv(f'{cartella_estrazione_modello}/df_0_24_{s}.csv', index=True, header=True, na_rep=np.nan, mode='w')
            df_24_48.to_csv(f'{cartella_estrazione_modello}/df_24_48_{s}.csv', index=True, header=True, na_rep=np.nan, mode='w')
            
            # TODO va fatto un altro postprocessing a quelli di ECMWF per calcolare la tp3
            
    if modello_da_estrarre == 'MOLOCH_sfc':
        range_date_0_24  = pd.date_range(str(range_date[0]), str(range_date[-1] + pd.DateOffset(hours=24)), freq='1h')
        range_date_24_48 = pd.date_range(str(range_date[1]), str(range_date[-1] + pd.DateOffset(hours=48)), freq='1h')
        
        for s in lista_stazioni:
            if os.path.exists(f'{cartella_estrazione_modello}/df_0_24_{s}.csv') and os.path.exists(f'{cartella_estrazione_modello}/df_0_24_{s}.csv'):
                print(f' ! {cartella_estrazione_modello}/df_0_24_{s}.csv e {cartella_estrazione_modello}/df_24_48_{s}.csv già esistono. Continuo.')
                continue
    
            df_0_24  = pd.DataFrame(np.nan, index=range_date_0_24, columns=['A', 'B', 'C', 'D'])
            df_24_48 = pd.DataFrame(np.nan, index=range_date_24_48, columns=['A', 'B', 'C', 'D'])
    
            lat_s = df_coordinate.loc[s, 'Latitude']
            lon_s = df_coordinate.loc[s, 'Longitude']
    
            indici_A, indici_B, indici_C, indici_D = prendi_4_indici(lat_s, lon_s, df_mesh_lat, df_mesh_lon)
    
            for data in range_date:
                cartella_campi_estratti = f"{cartella_estrazione_precipitazione}/Campi/{regione}/{modello_da_estrarre}/{str(data).split()[0]}"
                
                if len(os.listdir(cartella_campi_estratti)) == 0:
                    print(f' ! La cartella {cartella_campi_estratti} non contiene un numero sufficiente di file. Continuo.')
                    continue
                
                # log_ciclo_for([[f'{modello_da_estrarre} · Stazione ', s, lista_stazioni], ['Data ', data, list(range_date)]])
                print(s, data)
                print(f'{modello_da_estrarre} · Stazione {s} - Data {str(data)}')
                                
                for campo_estratto in sorted(os.listdir(cartella_campi_estratti)):
                    df_campo_estratto = pd.read_csv(f'{cartella_campi_estratti}/{campo_estratto}', index_col=0) # kg m**-2 == mm
                    
                    valore_A = df_campo_estratto.iloc[indici_A].values[0][0]
                    valore_B = df_campo_estratto.iloc[indici_B].values[0][0]
                    valore_C = df_campo_estratto.iloc[indici_C].values[0][0]
                    valore_D = df_campo_estratto.iloc[indici_D].values[0][0]
                    
                    flt = int(campo_estratto.split('_')[0].split('+')[-1])
                    riga = data + pd.DateOffset(hours=flt)
                    
                    if flt in np.arange(25):
                        df_0_24.loc[riga, 'A'] = valore_A
                        df_0_24.loc[riga, 'B'] = valore_B
                        df_0_24.loc[riga, 'C'] = valore_C
                        df_0_24.loc[riga, 'D'] = valore_D
                    
                    elif flt in np.arange(25, 49):
                        df_24_48.loc[riga, 'A'] = valore_A
                        df_24_48.loc[riga, 'B'] = valore_B
                        df_24_48.loc[riga, 'C'] = valore_C
                        df_24_48.loc[riga, 'D'] = valore_D
                    
            df_0_24.to_csv(f'{cartella_estrazione_modello}/df_0_24_{s}.csv', index=True, header=True, na_rep=np.nan, mode='w')
            df_24_48.to_csv(f'{cartella_estrazione_modello}/df_24_48_{s}.csv', index=True, header=True, na_rep=np.nan, mode='w')
    
    if modello_da_estrarre == 'BOLAM':
        range_date_0_24  = pd.date_range(str(range_date[0]), str(range_date[-1] + pd.DateOffset(hours=24)), freq='3h')
        range_date_24_48 = pd.date_range(str(range_date[1]), str(range_date[-1] + pd.DateOffset(hours=48)), freq='3h')
    
        for s in lista_stazioni:
            if os.path.exists(f'{cartella_estrazione_modello}/df_0_24_{s}.csv') and os.path.exists(f'{cartella_estrazione_modello}/df_0_24_{s}.csv'):
                print(f' ! {cartella_estrazione_modello}/df_0_24_{s}.csv e {cartella_estrazione_modello}/df_24_48_{s}.csv già esistono. Continuo.')
                continue
    
            df_0_24  = pd.DataFrame(np.nan, index=range_date_0_24, columns=['A', 'B', 'C', 'D'])
            df_24_48 = pd.DataFrame(np.nan, index=range_date_24_48, columns=['A', 'B', 'C', 'D'])
    
            lat_s = df_coordinate.loc[s, 'Latitude']
            lon_s = df_coordinate.loc[s, 'Longitude']
    
            indici_A, indici_B, indici_C, indici_D = prendi_4_indici(lat_s, lon_s, df_mesh_lat, df_mesh_lon)
            
            for data in range_date:
                cartella_campi_estratti = f"{cartella_estrazione_precipitazione}/Campi/{regione}/{modello_da_estrarre}/{str(data).split()[0]}"
                
                if len(os.listdir(cartella_campi_estratti)) == 0:
                    print(f' ! La cartella {cartella_campi_estratti} non contiene un numero sufficiente di file. Continuo.')
                    continue
                
                # log_ciclo_for([[f'{modello_da_estrarre} · Stazione ', s, lista_stazioni], ['Data ', data, list(range_date)]])
                print(f'{modello_da_estrarre} · Stazione {s} - Data {str(data)}')
                    
                for campo_estratto in sorted(os.listdir(cartella_campi_estratti)):
                    df_campo_estratto = pd.read_csv(f'{cartella_campi_estratti}/{campo_estratto}', index_col=0) # kg m**-2 == mm
                    
                    valore_A = df_campo_estratto.iloc[indici_A].values[0][0]
                    valore_B = df_campo_estratto.iloc[indici_B].values[0][0]
                    valore_C = df_campo_estratto.iloc[indici_C].values[0][0]
                    valore_D = df_campo_estratto.iloc[indici_D].values[0][0]
                    
                    flt = int(campo_estratto.split('_')[0].split('+')[-1])
                    riga = data + pd.DateOffset(hours=flt)
                    
                    if flt in np.arange(25):
                        df_0_24.loc[riga, 'A'] = valore_A
                        df_0_24.loc[riga, 'B'] = valore_B
                        df_0_24.loc[riga, 'C'] = valore_C
                        df_0_24.loc[riga, 'D'] = valore_D
                    
                    elif flt in np.arange(25, 49):
                        df_24_48.loc[riga, 'A'] = valore_A
                        df_24_48.loc[riga, 'B'] = valore_B
                        df_24_48.loc[riga, 'C'] = valore_C
                        df_24_48.loc[riga, 'D'] = valore_D
                    
            df_0_24.to_csv(f'{cartella_estrazione_modello}/df_0_24_{s}.csv', index=True, header=True, na_rep=np.nan, mode='w')
            df_24_48.to_csv(f'{cartella_estrazione_modello}/df_24_48_{s}.csv', index=True, header=True, na_rep=np.nan, mode='w')

# %%
# ===
# ====== CUMULATE

# cumulate = [1, 3, 6, 12, 24]
cumulate = [1, 3]
soglie_cumulata = [3, 6, 12, 24] # Soglie di validità del dato. [3, 6, 12, 24] è la condizione più restrittiva: deve esserci tutto.
lista_flt = ['0_24', '24_48']

if crea_cumulate:
    cartella_estrazione_modello = f'{cartella_estrazione_precipitazione}/Cumulate/{regione}/{modello_da_estrarre}'
    print(f'\nCreata cartella {cartella_estrazione_modello}\n')
    os.makedirs(cartella_estrazione_modello, exist_ok=True)

    cartella_file_puntuali_grezzi = f'{cartella_estrazione_precipitazione}/Punti/{regione}/{modello_da_estrarre}'
    
    lista_file_puntuali_grezzi_0_24  = sorted([x for x in os.listdir(cartella_file_puntuali_grezzi) if '0_24' in x])
    lista_file_puntuali_grezzi_24_48 = sorted([x for x in os.listdir(cartella_file_puntuali_grezzi) if '24_48' in x])

    if modello_da_estrarre == 'ECMWF':
        
        for lista, flt in zip([lista_file_puntuali_grezzi_0_24, lista_file_puntuali_grezzi_24_48], lista_flt):
            
            for l in lista:
                df = pd.read_csv(f'{cartella_file_puntuali_grezzi}/{l}', index_col=0, parse_dates=True)
                df = df.reindex(pd.date_range(range_date[0], range_date[-1], freq='1H'))
                
                for valore_cumulata in cumulate:

                    df_cumulata_totale = pd.DataFrame()
                    
                    if valore_cumulata == 1:
                        continue
                    
                    cartella_estrazione_modello_cumulata = f'{cartella_estrazione_modello}/{valore_cumulata}H'
                    # print(f'\nCreata cartella {cartella_estrazione_modello_cumulata}\n')
                    os.makedirs(cartella_estrazione_modello_cumulata, exist_ok=True)
                    
                    if os.path.exists(f'{cartella_estrazione_modello_cumulata}/{l}'):
                        print(f'{cartella_estrazione_modello_cumulata}/{l} già esiste. Continuo.')
                        continue
                
                    log_ciclo_for([[f'{modello_da_estrarre} · FLT ', flt, lista_flt],
                                   ['File stazione ', l, lista],
                                   ['Cumulata ', valore_cumulata, cumulate]])
                    
                    for r in range_date[:-1]: # [:-1] perché l'ultima cumulata dell'ultimo giorno non posso farla
                        
                        df_cumulata = pd.DataFrame(np.nan, index=pd.date_range(r+pd.Timedelta(hours=valore_cumulata), r+pd.Timedelta(hours=24), freq=f'{valore_cumulata}H'), columns=df.columns)
                        
                        for i in df_cumulata.index:
                            if i - pd.Timedelta(hours=valore_cumulata) == r:

                                if valore_cumulata == 3:
                                    df_cumulata.loc[i] = 0
                                    
                                else:
                                    # Per ora faccio solo le 3H
                                    pass
                                
                            else:
                                df_cumulata.loc[i] = df.loc[i] - df.loc[i - pd.Timedelta(hours=valore_cumulata)]
                                # print(f'{str(i)} - {str(i - pd.Timedelta(hours=3))}')
                        
                        df_cumulata = df_cumulata.applymap(lambda x: x if (x >= 0) else 0) # lo faccio perché a volte ho numeri negativi...
                        df_cumulata_totale = pd.concat([df_cumulata_totale, df_cumulata], axis=0)

                    df_cumulata_totale.to_csv(f'{cartella_estrazione_modello_cumulata}/{l}', mode='w', index=True, header=True, na_rep=np.nan)
                    
                    df_cumulata_totale['A'].plot()
                    plt.title(f"{flt} {l.split('_')[-1].split('.')[0]} cumulata {valore_cumulata} h")
                    plt.show()
                    plt.close()
                
                ### test
                # if flt == '0_24':
                #     df.iloc[0, :] = 0 # Il primo istante previsionale ha cumulata sempre 0

                # a = df.loc[pd.date_range('2021-10-04 00:00:00', '2021-10-05 00:00:00', freq='3h')]
                # a.iloc[0, :] = 0
                # a_shift = a.shift(periods= + 1)
                # cum = a - a_shift
    
    if modello_da_estrarre == 'MOLOCH_sfc' or modello_da_estrarre == 'BOLAM':

        for lista, flt in zip([lista_file_puntuali_grezzi_0_24, lista_file_puntuali_grezzi_24_48], ['0_24', '24_48']):
        
            for l in lista:
                df_stazione_precipitazione = pd.read_csv(f'{cartella_file_puntuali_grezzi}/{l}', index_col=0, parse_dates=True)

                # ===
                # ======
                
                for valore_cumulata in cumulate:
                    
                    if modello_da_estrarre == 'BOLAM' and valore_cumulata == 1:
                        continue
                    
                    else:
                        cartella_output_cumulata = f'{cartella_estrazione_modello}/{valore_cumulata}H'
                        print(f'\nCreata cartella {cartella_output_cumulata}\n')
                        os.makedirs(cartella_output_cumulata, exist_ok=True)
                    
                    if os.path.exists(f'{cartella_output_cumulata}/{l}'):
                        print(f' ! {cartella_output_cumulata}/{l} già esiste. Continuo.')
                        continue
                
                    if valore_cumulata == 1:
                        continue
                    
                    df_stazione_precipitazione_cumulata = pd.DataFrame()
                    gruppi_precipitazione = list(df_stazione_precipitazione.groupby(pd.Grouper(freq=f'{valore_cumulata}H')))
                    
                    log_ciclo_for([[f'{modello_da_estrarre} · File stazione ', l, lista], ['Cumulata ', valore_cumulata, cumulate]])

                    for gruppo in gruppi_precipitazione:
                        istante_di_riferimento = gruppo[0] + pd.Timedelta(hours=valore_cumulata)
                        cumulata = gruppo[1].sum().to_frame().T
                        if len(gruppo[1]) == 0:
                            istante_cumulata = pd.DataFrame(np.nan, index=[istante_di_riferimento], columns=gruppo[1].columns)
                        
                        else:
                            if len(gruppo[1].dropna()) / len(gruppo[1]) >= soglie_cumulata[cumulate.index(valore_cumulata) - 1] / valore_cumulata:
                                istante_cumulata = pd.DataFrame(cumulata.values, index=[istante_di_riferimento], columns=gruppo[1].columns)
                                
                            else:
                                print(f'{istante_di_riferimento} - Condizione NON raggiunta: {len(gruppo[1].dropna())/len(gruppo[1])} < {soglie_cumulata[cumulate.index(valore_cumulata)-1]/valore_cumulata}')
                                istante_cumulata = pd.DataFrame(np.nan, index=[istante_di_riferimento], columns=gruppo[1].columns)
                                
                        df_stazione_precipitazione_cumulata = pd.concat([df_stazione_precipitazione_cumulata, istante_cumulata])
                    
                    df_stazione_precipitazione_cumulata.to_csv(f'{cartella_output_cumulata}/{l}', mode='w', index=True, header=True, na_rep=np.nan)
    
print('\n\nDone estrazione_precipitazione.py')
