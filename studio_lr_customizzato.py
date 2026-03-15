
"""Studio del learning rate customizzato."""

import os
import math
import configparser

import numpy as np
import matplotlib.pyplot as plt

plt.rc('font', weight='normal', size=6)

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/test/rete_pioggia',
    '/run/media/daniele.carnevale/Daniele2TB/test/rete_pioggia',
    '/project/meteo/DanieleC/rete_pioggia',
    '/auto_teo/teo_fs/dcarnevale/rete_pioggia'
]

os.chdir([x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0])
del (lista_possibili_cartelle_lavoro)

config = configparser.ConfigParser()
config.read('./config.ini')

#############
#############

epoch = np.arange(1, 100)
cla_reg = 'CLA'

lr_iniziale = float(config.get(f'TRAINING-{cla_reg}', 'lr_iniziale'))
lr_minimo = float(config.get(f'TRAINING-{cla_reg}', 'lr_minimo'))
max_epoche = int(config.get(f'TRAINING-{cla_reg}', 'max_epoche'))
n_epoche_al_minimo = int(max_epoche * 0.3)


if config.get(f'TRAINING-{cla_reg}', 'tipo_di_decrescita') == 'lineare':
    lr = lr_iniziale + (lr_minimo - lr_iniziale) / (max_epoche - n_epoche_al_minimo) * epoch
    lr = np.clip(lr, a_min=lr_minimo, a_max=lr_iniziale)

elif config.get(f'TRAINING-{cla_reg}', 'tipo_di_decrescita') == 'esponenziale':
    lr = lr_iniziale * ((lr_minimo / lr_iniziale) ** (1 / (max_epoche - n_epoche_al_minimo))) ** epoch
    lr = np.clip(lr, a_min=lr_minimo, a_max=lr_iniziale)

elif config.get(f'TRAINING-{cla_reg}', 'tipo_di_decrescita') == 'esponenziale_sinusoidale':
    alpha = 0.09
    beta = 0.2
    T = 4
    b = 0.1
    esp = math.e
    fattore_per_corr_il_massimo = 0.36
    # per anticipare il minimo diminuisci T o aumenta alpha
    
    lr = lr_iniziale * fattore_per_corr_il_massimo * esp ** (-alpha * epoch / T) * (np.sin(beta * (epoch / (b * 2 * math.pi))) + esp ** (-alpha * epoch / T) + 1)
    lr = np.clip(lr, a_min=lr_minimo, a_max=lr_iniziale)


### Plot
plt.plot(epoch, lr)
plt.ticklabel_format(axis='y', style='scientific')
plt.axhline(y=lr_iniziale, color='r', linestyle='--', zorder=-2)
plt.axhline(y=lr_minimo, color='r', linestyle='--', zorder=-2)
plt.xlabel('Epochs')
plt.ylabel('Learning Rate')
# plt.savefig(f'{cartella_output}/funzione_learning_rate_{cla_reg}.png', dpi=300, format='png', bbox_inches='tight')
plt.show()
plt.close()
