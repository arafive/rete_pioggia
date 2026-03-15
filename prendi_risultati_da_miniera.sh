#!/bin/sh
# Copyright (C) 2024 daniele <daniele@skaftafell>

# Esempio:
# bash prendi_risultati_da_miniera.sh 1720721083

lista_ID=$@
for ID in $@; do
    rsync -rahzPuvv --info=progress2 dcarnevale@linuxge.ge.infn.it:/mnt/project_mnt/meteo_fs/DanieleC/rete_pioggia/plot/plot_"${ID}" ./plot
    rsync -rahzPuvv --info=progress2 dcarnevale@linuxge.ge.infn.it:/mnt/project_mnt/meteo_fs/DanieleC/rete_pioggia/training/training_"${ID}" ./training
    rsync -rahzPuvv --info=progress2 dcarnevale@linuxge.ge.infn.it:/mnt/project_mnt/meteo_fs/DanieleC/rete_pioggia/predict/predict_"${ID}" ./predict
done

echo
echo Done

exit 0
