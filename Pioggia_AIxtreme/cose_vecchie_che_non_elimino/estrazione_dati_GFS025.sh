#!/bin/bash

contatore=1
# le date sono 1461 (4 anni)
while [ $contatore -le 1500 ];
do
    python3 /home/Estrazioni_AIextreme/estrazione_dati_GFS025.py
    echo " - "
    echo " - - "
    echo " - - - RESTART"
    echo " - - "
    echo " - "
    let contatore++
done

echo " - "
echo "Done"
echo " - "

exit 0
