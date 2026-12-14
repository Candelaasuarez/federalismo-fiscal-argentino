import os
_AQUI=os.path.dirname(os.path.abspath(__file__))
DATOS=os.path.join(_AQUI,'..','..','datos')+os.sep
SALIDA=os.path.join(_AQUI,'..','..','salida')+os.sep
os.makedirs(SALIDA,exist_ok=True)
import pandas as pd, numpy as np
# Cuadro 7.5 Porto (2016), pesos per capita 2010: RP real, RT real, T real, CF, NF, DF
raw="""Buenos Aires;1600;3751;2151;1563;5294;3732
CABA;5277;6557;1281;3471;6375;2904
Catamarca;1206;10075;8869;1880;7543;5663
Chaco;568;6706;6139;1128;5987;4858
Chubut;5042;10357;5315;5240;8715;3475
Córdoba;1573;5079;3506;1566;5111;3545
Corrientes;552;4414;3862;1186;5693;4507
Entre Ríos;1172;6110;4938;1543;5162;3618
Formosa;456;9484;9027;1126;6558;5432
Jujuy;536;6706;6170;1184;5503;4319
La Pampa;2214;11670;9455;1891;7905;6014
La Rioja;485;9726;9241;1199;6913;5715
Mendoza;1625;5161;3536;1960;5351;3391
Misiones;909;5022;4113;1464;4095;2631
Neuquén;6238;12301;6062;5805;6801;997
Río Negro;2001;7031;5029;2191;7485;5294
Salta;1020;4609;3588;1380;6195;4815
San Juan;1083;6055;4973;1521;5824;4303
San Luis;1489;8545;7055;1433;6100;4667
Santiago del Estero;475;6569;6093;1099;6310;5212
Santa Cruz;6534;19897;13363;6086;12495;6409
Santa Fe;1556;4800;3244;1750;5211;3461
Tierra del Fuego;5293;19818;14525;4808;7396;2588
Tucumán;1110;5522;4412;1705;4704;2999"""
p=pd.DataFrame([l.split(';') for l in raw.split('\n')],columns=['prov','RP','RT','T','CF','NF','DF']).set_index('prov').astype(float)
# Transfer real millones (cuadro 7.12) -> population
tm={'Buenos Aires':33611,'CABA':3701,'Catamarca':3262,'Chaco':6478,'Chubut':2706,'Córdoba':11602,'Corrientes':3833,'Entre Ríos':6104,'Formosa':4786,'Jujuy':4154,'La Pampa':3016,'La Rioja':3083,'Mendoza':6148,'Misiones':4531,'Neuquén':3342,'Río Negro':3212,'Salta':4358,'San Juan':3387,'San Luis':3050,'Santiago del Estero':5326,'Santa Cruz':3661,'Santa Fe':10363,'Tierra del Fuego':1848,'Tucumán':6389}
p['pop_implied']=pd.Series(tm)*1e6/p['T']
p.to_pickle(SALIDA+'porto2010.pkl')
