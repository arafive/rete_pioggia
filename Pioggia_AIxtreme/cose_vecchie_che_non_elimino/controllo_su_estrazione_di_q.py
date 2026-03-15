
import os

import pandas as pd
import numpy as np

modello = 'ECMWF'

# work_dir = '/home/daniele/ARPAL/Pioggia_AIxtreme'
work_dir = '/media/daniele/Caradhras'

sub_work_dir = f'{work_dir}/Estrazioni_AIxtreme/Liguria/{modello}'

lista_stazioni = os.listdir(sub_work_dir)
stazioni_da_rifare = []

for s in lista_stazioni:
    lista_date_estratte = os.listdir(f'{sub_work_dir}/{s}/q')
    data_1 = pd.read_csv(f'{sub_work_dir}/{s}/q/2020_01_01_00-00-00.csv', index_col=0, parse_dates=True)
    data_2 = pd.read_csv(f'{sub_work_dir}/{s}/q/2023_12_31_00-00-00.csv', index_col=0, parse_dates=True)
    
    massimo_1 = data_1.values.max()
    minimo_1 = data_1.values.min()
    
    massimo_2 = data_2.values.max()
    minimo_2 = data_2.values.min()

    # print(f'{s} - massimo_1 {massimo_1}')
    # print(f'{s} - minimo_1 {minimo_1}')

    # print(f'{s} - massimo_2 {massimo_2}')
    # print(f'{s} - minimo_2 {minimo_2}')

    if minimo_1 == 0.0 and massimo_1 < 0.011:
        print(f'stazione {s} da ricontrollare')
        stazioni_da_rifare.append(s)

print(stazioni_da_rifare)



