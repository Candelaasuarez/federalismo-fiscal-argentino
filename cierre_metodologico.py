"""Cierre reproducible 2022 y auditoría EXPLÍCITA de resultados publicados 2010.
Fuentes: Porto (2016), cuadros 7.5, 7.10-7.13, A2.9; bases originales del proyecto.
No constituye réplica desde insumos primarios 2010.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
OUT=ROOT/'salida_horizontal';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(P))
# Cálculo 2022 con unidad comparable: hogares con NBI vs hogares IPMH.
# Se reutiliza la ejecución anterior; no se cambian insumos ni universo.
# Necesidad desagregada y pesos de funciones quedan en las tablas base.
D=pd.read_pickle(OUT/'datos_integrados.pkl')
old=pd.read_pickle(OUT/'resultados_2022.pkl')
base_tables=pd.read_pickle(OUT/'cuadros_2022.pkl')
comp=pd.read_csv(OUT/'comparacion_NBI_IPMH.csv').set_index('provincia')
idx=D.index;pop=D.pob_total;G=D.G;rp=old['NBI']['rp'];cf=old['NBI']['cf']
# Recuperar pesos 2022 (mismas funciones ambos escenarios)
w=base_tables['NBI']['C01_necesidad_metodo']['Ponderación_2022_pct']/100
# recuperar repartos NBI persona/IPMH hogar para controlar la estimación puente de NBI hogares
shares=old['NBI']['NS'].copy()
# En el código original la privación es sh(personas NBI); corregir a sh(hogares NBI)
def share(x):return x/x.sum()
oldpr=share(D.nbi_personas_2022)
newpr=share(D.nbi_hog_2022)
delta=newpr-oldpr
# Sólo cambian necesidades vinculadas al NBI; pobreza se deja igual. 
shares['Salud: atención']=shares['Salud: atención']+delta/3
shares['Agua y alcantarillado']=shares['Agua y alcantarillado']+delta/3
shares['Vivienda y urbanismo']=shares['Vivienda y urbanismo']+delta/3
shares['Promoción y asistencia social']=shares['Promoción y asistencia social']+delta/2
shares['Trabajo']=shares['Trabajo']+delta/2
assert (shares.sum()-1).abs().max()<1e-10
nf_h=shares.mul(w,axis=1).sum(axis=1)*G.sum()
assert np.isclose(nf_h.sum(),G.sum())
# NBI por hogares e IPMH por hogares: comparables en unidad de observación, NO en definición de carencias.
nf_p=old['NBI']['nf'];nf_i=old['IPMH']['nf'];df_func=lambda nf:(nf-cf).clip(lower=0).pipe(share)*100
rows=pd.DataFrame({'provincia':D.nombre,'poblacion':pop,
    'NBI_personas_NF_pc':nf_p/pop,'NBI_hogares_NF_pc':nf_h/pop,
    'IPMH_hogares_NF_pc':nf_i/pop,
    'NBI_personas_cuota_pct':df_func(nf_p),
    'NBI_hogares_cuota_pct':df_func(nf_h),
    'IPMH_hogares_cuota_pct':df_func(nf_i),
    'Cambio_IPMH_vs_NBI_hogares_pp':df_func(nf_i)-df_func(nf_h),
    'Cambio_IPMH_vs_NBI_hogares_NF_pct':(nf_i/nf_h-1)*100,
    'Esfuerzo_pct':rp/cf*100})
rows.to_csv(OUT/'comparacion_homogenea_2022.csv',index=False,encoding='utf-8-sig')
# Generar las 13 tablas NBI con el puente completo sin afectar resultados existentes
from horizontal_2022 import calc_tablas
nt=calc_tablas('NBI_HOGARES',cf,rp,nf_h,old['NBI']['comp'])
for title,t in nt.items():
 path=OUT/'cuadros_nbi_hogares';path.mkdir(exist_ok=True)
 t.to_csv(path/(title+'.csv'),encoding='utf-8-sig')
pd.to_pickle(nt,OUT/'tablas_nbi_hogares.pkl')
# --- auditoría histórica, todos los montos transcritos y comparados ---
raw=pd.read_pickle(ROOT/'salida'/'porto2010.pkl')
n=raw.index.tolist()
# Porto cuadro 7.12, millones de pesos, no inventar distribuciones.
m7=[46816,9819,2213,5221,1844,10781,4549,4489,3030,3016,2008,2002,5569,2889,688,3384,5772,2995,2098,4574,1961,10542,406,5286]
# Porto cuadro 7.10, porcentajes publicados
s710=[32.98,6.92,1.56,3.68,1.30,7.59,3.20,3.16,2.13,2.12,1.41,1.41,3.92,2.04,.48,2.38,4.07,2.11,1.48,3.22,1.38,7.43,.29,3.72]
# Porto A2.9 (2010): capacidad fiscal, necesidad fiscal, disparidad, en pesos por habitante
ac=[1593,3218,1737,1265,4950,1559,1325,1569,1259,1307,1958,1403,2006,1441,5490,2142,1480,1635,1658,1268,5660,1642,4483,1273]
an=[4973,4991,6494,5819,6120,5279,5770,5778,6256,5929,6409,6501,5557,5656,5452,5737,6045,5812,5876,6148,7951,5299,5955,5403]
ad=[3381,1773,4757,4554,1170,3720,4445,4209,4997,4622,4451,5098,3551,4215,0,3595,4565,4177,4218,4880,2292,3657,1473,4130]
# Comprobación de un posible error de transcripción en el anexo: TDF 5955 vs tabla A2.4 5955; A2.9 necesidad 5955
anx=pd.DataFrame({'provincia':n,'CF_anexo':ac,'NF_anexo':an,'DF_anexo':ad,'poblacion_implicita_obs':raw.pop_implied.values})
anx['identidad_error_pc']=anx.CF_anexo+anx.DF_anexo-anx.NF_anexo
for k in ['CF','NF','DF']:
 col=k+'_anexo';anx[k+'_media_poblacional']=(anx[col]*anx.poblacion_implicita_obs).sum()/anx.poblacion_implicita_obs.sum()
anx.to_csv(OUT/'porto2010_anexo_A2_9.csv',index=False,encoding='utf-8-sig')
P0=raw.pop_implied
r=pd.DataFrame({'provincia':n,'poblacion_2010_derivada_de_T_obs':P0.values,
               'DF_pc_cuadro_7_5':raw.DF.values,
               'T_obs_millones_cuadro_7_12':(raw['T']*P0/1e6).values,
               'T_estimado_millones_cuadro_7_12':m7,
               'T_estimado_cuota_cuadro_7_10_pct':s710})
r['cuota_recalculada_desde_7_12_pct']=100*r.T_estimado_millones_cuadro_7_12/r.T_estimado_millones_cuadro_7_12.sum()
r['DF_pc_implicita_en_7_12']=1e6*r.T_estimado_millones_cuadro_7_12/r.poblacion_2010_derivada_de_T_obs
r['diferencia_DF_pc_7_12_vs_7_5']=r.DF_pc_implicita_en_7_12-r.DF_pc_cuadro_7_5
r['cuota_si_7_5_por_poblacion_pct']=100*r.DF_pc_cuadro_7_5*r.poblacion_2010_derivada_de_T_obs / (r.DF_pc_cuadro_7_5*r.poblacion_2010_derivada_de_T_obs).sum()
r['diferencia_cuotas_pp']=r.cuota_si_7_5_por_poblacion_pct-r.T_estimado_cuota_cuadro_7_10_pct
r['error_reproduccion_7_10_pp']=r.cuota_recalculada_desde_7_12_pct-r.T_estimado_cuota_cuadro_7_10_pct
r.to_csv(OUT/'auditoria_2010_tablas_7_5_7_10_7_12.csv',index=False,encoding='utf-8-sig')
# Rehacer transición a 5 y 10 años usando monto inicial original y distribución del cuadro 7.12
m0=r.T_obs_millones_cuadro_7_12; T0=m0.sum();q=r.T_estimado_millones_cuadro_7_12/r.T_estimado_millones_cuadro_7_12.sum()
trans=pd.DataFrame({'provincia':n,'T_2010_millones':m0,'cuota_marginal_pct':q*100})
for y in [5,10]:
 trans[f'T_{y}_recalculado_millones']=m0+T0*((1.03)**y-1)*q
 trans[f'participacion_{y}_pct']=100*trans[f'T_{y}_recalculado_millones']/trans[f'T_{y}_recalculado_millones'].sum()
trans.to_csv(OUT/'auditoria_2010_transicion.csv',index=False,encoding='utf-8-sig')
summary={'n_provincias':len(raw),'T_observada_total_millones':T0,'T_simulada_total_millones':sum(m7),
 'C7_5_CF_total_impreso':1823,'C7_5_CF_media_recalculada':np.average(raw.CF,weights=P0),
 'C7_5_NF_total_impreso':5362,'C7_5_NF_media_recalculada':np.average(raw.NF,weights=P0),
 'CA2_9_CF_total_impreso':1823,'CA2_9_CF_media_recalculada':np.average(anx.CF_anexo,weights=P0),
 'CA2_9_NF_total_impreso':5362,'CA2_9_NF_media_recalculada':np.average(anx.NF_anexo,weights=P0),
 'C7_10_max_err_con_7_12_pp':r.error_reproduccion_7_10_pp.abs().max(),
 'C7_10_max_err_con_7_5_pp':r.diferencia_cuotas_pp.abs().max(),
 'BA_7_10_cuota_pub_pct':r.iloc[0].T_estimado_cuota_cuadro_7_10_pct,
 'BA_7_5_cuota_calculada_pct':r.iloc[0].cuota_si_7_5_por_poblacion_pct}
pd.DataFrame([summary]).T.rename(columns={0:'valor'}).to_csv(OUT/'resumen_auditoria_2010.csv',encoding='utf-8-sig')
print('AUDITORÍA DE PORTO 2010:',summary)
print('NEA 2022 comparable hogares:')
print(rows[rows.provincia.isin(['Formosa','Chaco','Corrientes','Misiones'])].round(2).to_string(index=False))
