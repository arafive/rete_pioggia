#!/bin/bash

# BOLAM08 -> lapr (8.0.0) [K/m]

# cdo outputtab,param,name,date,time,value -selname,lapr -remapnn,lon=9/lat=44 bo08_2020010100.grib2

###
# GFS025 -> tp (Total Precipitation, [kg m-2])
#           acpcp (Convective precipitation (water) [kg m-2])
# grib_ls -w typeOfLeve=surface,shortName=tp/acpcp GRIBFILEAAB.grib
# grib_get_data -w shortName=tp GRIBFILEAAB.grib > aaa
#
# !!! Ci sono 2 tp e 2 acpcp (esempio: grib_ls GRIBFILEAAD.grib) ma una accumula tutto dall'inizio e una solo in 3 ore
#
# grib_dump -w shortName=tp,forecastTime=6 GRIBFILEAAD.grib
#
# grib_ls -w shortName=tp GRIBFILEAA*
#
#
