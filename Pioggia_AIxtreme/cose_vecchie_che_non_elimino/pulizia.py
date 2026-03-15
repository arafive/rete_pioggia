import os

import pandas as pd

# for i in `ls`; do echo $i, `ls $i | wc -l`; done

modello = 'MOLOCH'
range_date = pd.date_range('2020-01-01', '2023-12-31', freq='1D')
# cartella_lavoro = '/media/daniele/Caradhras/Estrazioni_AIxtreme/Liguria'
cartella_lavoro = '/media/daniele/Caradhras'

if modello == 'ECMWF':
    variabili_cartelle_da_eliminare = ['tp', 'cp', '10fg3', 'sp', 'fg10', 'mx2t6sfc', 'mx2t3sfc', 'mn2t6sfc', 'mn2t3sfc']
    cartella_modello = f'{cartella_lavoro}/{modello}'
    lista_stazioni = [x for x in os.listdir(cartella_modello) if x != 'tmp']

    for stazione in lista_stazioni:
        for variabile in variabili_cartelle_da_eliminare:
            comando = f'rm -rf {cartella_modello}/{stazione}/{variabile}'
            print(comando)
            os.system(comando)

if modello == 'GFS025':
    variabili_cartelle_da_eliminare = ['tp3', 'cp3']
    cartella_modello = f'{cartella_lavoro}/{modello}'
    lista_stazioni = [x for x in os.listdir(cartella_modello) if x != 'tmp']

    for stazione in lista_stazioni:
        for variabile in variabili_cartelle_da_eliminare:
            comando = f'rm -rf {cartella_modello}/{stazione}/{variabile}'
            print(comando)
            os.system(comando)

# %%
if modello == 'MOLOCH':
    for data in range_date:
        data_fmt = data.strftime(format='%Y/%m/%d')
        if os.path.exists(f'{cartella_lavoro}/MOLOCH/{data_fmt}'):
            comando = f'rm {cartella_lavoro}/MOLOCH/{data_fmt}/*sfc*'
            print(comando)
            os.system(comando)

print('\n\nDone')
