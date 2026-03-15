
# elimino alcune cartelle

import os

modello = 'ECMWF'

# work_dir = '/home/daniele/ARPAL/Pioggia_AIxtreme'
work_dir = '/media/daniele/Caradhras'

sub_work_dir = f'{work_dir}/Estrazioni_AIxtreme/Liguria/{modello}'

# da_eliminare = ['q', 'mn2t3sfc', 'mn2t6sfc', 'mx2t3sfc', 'mx2t6sfc', 'fg10']
da_eliminare = ['q']

stazioni_da_eliminare = sorted(os.listdir(sub_work_dir))

for i in stazioni_da_eliminare:
    print(f'{i} - [{stazioni_da_eliminare.index(i)+1}/{len(stazioni_da_eliminare)}]')

    for j in da_eliminare:
        os.system(f'rm -rf {sub_work_dir}/{i}/{j}')

