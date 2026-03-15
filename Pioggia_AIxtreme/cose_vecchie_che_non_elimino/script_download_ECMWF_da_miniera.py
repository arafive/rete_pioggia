
import os
import pandas as pd

#  rsync -ahvvP dcarnevale@linuxge.ge.infn.it:/project/meteo/DanieleC/Estrazioni_AIxtreme/Liguria/ECMWF /home/daniele/ARPAL/Pioggia_AIxtreme/Estrazioni_AIxtreme/Liguria
#  rsync -ahvvP dcarnevale@linuxge.ge.infn.it:/project/meteo/DanieleC/Estrazioni_AIxtreme/Liguria/ECMWF/{stazione} /home/daniele/ARPAL/Pioggia_AIxtreme/Estrazioni_AIxtreme/Liguria/ECMWF'

regione = 'Liguria'
cartella_csv_stazioni = '/home/daniele/ARPAL/Pioggia_AIxtreme'

df_coordinate_uniche = pd.read_csv(f'{cartella_csv_stazioni}/df_coordinate_stazioni_da_estrarre_regione_{regione}.csv', index_col=0)

for stazione in df_coordinate_uniche.index[::-1]:
    comando = f'rsync -ahvvP dcarnevale@linuxge.ge.infn.it:/project/meteo/DanieleC/Estrazioni_AIxtreme/{regione}/ECMWF/{stazione} /home/daniele/ARPAL/Pioggia_AIxtreme/Estrazioni_AIxtreme/{regione}/ECMWF'
    os.system(comando)
    
print('\n\nDone.')
