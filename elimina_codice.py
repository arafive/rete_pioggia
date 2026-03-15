"""daniele.carnevale, data di creazione: Mon Mar 10 08:47:24 2025."""

import os
import sys

import numpy as np
import pandas as pd

from tabulate import tabulate

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/test/rete_pioggia',
    '/run/media/daniele.carnevale/Daniele2TB/test/rete_pioggia',
    '/project/meteo/DanieleC/rete_pioggia'
]

cartella_lavoro = [x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0]
os.chdir(cartella_lavoro)
del (lista_possibili_cartelle_lavoro)


try:
    id_da_eliminare = sys.argv[1]
    print()
    
    for i in ['training', 'predict', 'plot']:
        comando = f'rm -rf ./{i}/{i}_{id_da_eliminare}'
        
        if os.path.exists(f'./{i}/{i}_{id_da_eliminare}'):
            print(comando)
            os.system(comando)
        else:
            print(f'Cartella ./{i}/{i}_{id_da_eliminare} non trovata.')
            
except IndexError:
    print('\nNon è stato indicato nessun id da eliminare.')

################
################

lista_training = [x.split('_')[-1] for x in os.listdir('./training')]
lista_predict  = [x.split('_')[-1] for x in os.listdir('./predict')]
lista_plot     = [x.split('_')[-1] for x in os.listdir('./plot')]

lista_completa = sorted(list(set(lista_training + lista_predict + lista_plot)))

df = pd.DataFrame(np.nan, index=lista_completa, columns=['training', 'predict', 'plot'])

for i in lista_completa:
    if i in lista_training:
        df.loc[i, 'training'] = 1
    if i in lista_predict:
        df.loc[i, 'predict'] = 1
    if i in lista_plot:
        df.loc[i, 'plot'] = 1

print(f"\n{tabulate(df, tablefmt='simple', headers='keys')}\n")

print('\n\nDone')
