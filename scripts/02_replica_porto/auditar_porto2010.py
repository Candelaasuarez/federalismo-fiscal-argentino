"""Auditoría aritmética de cuadros 7.4-7.13 (2010) de Porto (2016).
NO reconstruye los insumos fiscales/sectoriales originales 2010, ausentes en fuentes.
Contrasta resultados de 2010 transcritos con identidades, estadísticos y publicaciones.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; OUT=ROOT/'salida_horizontal';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE)); from ineq import conc,gini
p=pd.read_pickle(ROOT/'salida'/'porto2010.pkl')
assert len(p)==24 and p[['RP','RT','T','CF','NF','DF','pop_implied']].notna().all().all()
checks=[]
def check(n,val,ref=None,tol=None):
 d=abs(val-ref) if ref is not None else np.nan
 checks.append({'control':n,'calculado':float(val),'valor_impreso':float(ref) if ref is not None else np.nan,
                'diferencia_absoluta':d,'tolerancia':tol if tol is not None else np.nan,
                'conforme':bool(d<=tol) if ref is not None else bool(val<=1.01)})
check('C7.5: error máximo |RP+T-RT| ($pc, redondeo)',float(abs(p.RP+p['T']-p.RT).max()))
check('C7.5: error máximo |CF+DF-NF| ($pc, redondeo)',float(abs(p.CF+p.DF-p.NF).max()))

# Independiente: el promedio ponderado recalculado desde las poblaciones 2010 implícitas en C7.12
# NO coincide plenamente con las filas TOTAL de C7.5 para CF y NF.
for k,val in [('RP',1823),('RT',5362),('T',3538),('CF',1823),('NF',5362),('DF',3538)]:
    check(f'C7.5 media nacional ponderada {k} ($pc)',float((p[k]*p.pop_implied).sum()/p.pop_implied.sum()),val,1.5)

# NBI 2010 adjunto sirve para una variable; no permite reconstruir subfunciones de gasto.
for grp,a,d,bench in [
    ('Real',p.RP,p.RT,{'GIa':.450,'GId':.260,'Cda':.150}),
    ('CF_NF',p.CF,p.NF,{'GIa':.320,'GId':.125,'Cda':.072})]:
    vals={'GIa':gini(a),'GId':gini(d),'Cda':conc(d,a)}
    for key,ref in bench.items():check(f'C7.7 {grp} {key}',vals[key],ref,0.008)
    vals['RS']=vals['GIa']-vals['GId'];vals['igualador']=vals['GIa']-vals['Cda'];vals['reranking']=vals['GId']-vals['Cda']
    # C7.7 índices CV y máximos para referencia adicional
    for name,s,reference in [('RP',a, .94 if grp=='Real' else .69),
                              ('Gastos',d,.53 if grp=='Real' else .26)]:
      check(f'C7.7 {grp} coeficiente variacion {name}',s.std(ddof=1)/s.mean(),reference,.02)
    bweights=p.pop_implied
    wb={'GIa':gini(a,bweights),'GId':gini(d,bweights),'Cda':conc(d,a,bweights)}
    expected={'Real':(.300,.190,.020),'CF_NF':(.190,.070,.020)}[grp]
    for (metric,value),ref in zip(wb.items(),expected):check(f'C7.8 {grp} {metric} ponderado',value,ref,.013)
# Rehacer reparto de disparidad (C7.10) usando los datos publicados de 7.5 y población implícita 7.12.
pop=p.pop_implied;total=(p['T']*pop).sum()
df_sh=(p.DF*pop)/(p.DF*pop).sum()
# Ley 20.221 requiere superficies 2010; recuperarlas de archivo 2022 (variable geográfica constante salvo TdF).
# Se exporta sólo la comprobación de la cuota por disparidad aquí; no se inventa la desagregación histórica.
cuota_pub={'Buenos Aires':32.98,'CABA':6.92,'Catamarca':1.56,'Chaco':3.68,'Corrientes':3.20,'Formosa':2.13,'Misiones':2.04,'Neuquén':0.48,'Tierra del Fuego':0.29,'Tucumán':3.72}
for provincia,ref in cuota_pub.items():check(f'C7.10 cuota disparidad {provincia} (pp)',100*df_sh.loc[provincia],ref,.15)
# Contrastar datos clave 7.4 (verificación de la transcripción 7.5 y no un insumo separado):
for provincia,rep,cf in [('Formosa',456,1126),('Chaco',568,1128),('Corrientes',552,1186),('Misiones',909,1464),('CABA',5277,3471)]:
 check(f'C7.4 RP {provincia}',p.loc[provincia,'RP'],rep,0)
 check(f'C7.4 CF {provincia}',p.loc[provincia,'CF'],cf,0)
re=pd.DataFrame(checks)
re.to_csv(OUT/'auditoria_porto2010_publicados.csv',index=False,encoding='utf-8-sig')
print(re[['control','calculado','valor_impreso','diferencia_absoluta','conforme']].to_string(index=False))
print('Auditorías aprobadas',re.conforme.sum(),'de',len(re))
if not re.conforme.all():
 print('ATENCIÓN: discrepancias superiores a tolerancia:');print(re.loc[~re.conforme].to_string(index=False))
