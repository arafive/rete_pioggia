#!/bin/bash

SCRIPT=$1
COMPUTER=$(hostname)
NPROC=$(echo $$)
LOG=${COMPUTER}_${NPROC}_${SCRIPT::-3}.log

echo $LOG
nohup python3 -u ./$SCRIPT &> $LOG &

