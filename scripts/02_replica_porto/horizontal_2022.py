"""Réplica horizontal 2022: dos escenarios completos y pruebas de sensibilidad.

Unidades monetarias: pesos corrientes 2022 salvo VAB (pesos constantes 2004).
NBI del método principal: PERSONAS en hogares con NBI (Porto 2016, p. 42).
IPMH del alternativo: HOGARES con privación patrimonial; no son unidades equivalentes.
La pobreza monetaria y la calidad de materiales INMAT NO están observadas aquí.
No inventar ambos datos; véase el informe de limitaciones.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SAL=ROOT/'salida_horizontal';SAL.mkdir(exist_ok=True)
DAT=ROOT/'datos'
sys.path.insert(0,str(HERE))
from ineq import gini,conc
D=pd.read_pickle(ROOT/'salida'/'base2022.pkl').copy()
assert len(D)==24 and D.pob_total.notna().all()
pop=D.pob_total.astype(float)
def norm(s):
 import unicodedata
 s=unicodedata.normalize('NFKD',str(s).strip()).encode('ascii','ignore').decode().upper()
 return {'CIUDAD AUTONOMA DE BUENOS AIRES':'CABA'}.get(s,s)
nbi=pd.read_csv(DAT/'nbi_censo_2010_2022.csv').set_index('provincia')
srt=pd.read_csv(DAT/'srt_masa_salarial_fiscal_2022.csv').set_index('provincia')
assert set(D.index)==set(nbi.index)==set(srt.index), (set(D.index)-set(nbi.index),set(D.index)-set(srt.index))
nbi=nbi.reindex(D.index);srt=srt.reindex(D.index)
assert (nbi.hogares_2022==D.hogares).all(), 'Los denominadores oficiales no coinciden con el censo integrado.'
assert (srt.meses_validos==12).all()
D['nbi_hog_2022']=nbi.hogares_nbi_2022
D['nbi_personas_2022']=nbi.personas_nbi_2022
D['srt_masa_anual_2022']=srt.srt_masa_salarial_anual_2022_pesos
D['G']=D.gf_tot-D.gf_segsoc-D.gf_deuda
assert np.all(D.G>0)
TAXES=['iibb','inmob','sellos','automotor']
sh=lambda x: x.astype(float)/x.astype(float).sum()
W0={'admin':'gf_admin','seguridad':'gf_seg','educacion':None,'salud':'gf_salud','agua':'gf_agua','vivienda':'gf_viv','promocion':'gf_promo','trabajo':'gf_trab','serv_urbanos':'gf_urb','economicos':'gf_eco'}
FUN=pd.Series({k:float((D.gf_educ+D.gf_cyt).sum()) if k=='educacion' else float(D[v].sum()) for k,v in W0.items()})
assert abs(FUN.sum()-D.G.sum())/D.G.sum()<1e-9
W=FUN/FUN.sum()*0.85
WF=pd.Series({'Administración':W.admin,'Seguridad':W.seguridad,
  'Educación básica':W.educacion*21.87/27.85,'Educación superior':W.educacion*1.87/27.85,
  'Educación resto':W.educacion*4.11/27.85,'Salud: atención':W.salud*6.55/9.81,
  'Salud: obras sociales':W.salud*3.26/9.81,'Agua y alcantarillado':W.agua,
  'Vivienda y urbanismo':W.vivienda,'Promoción y asistencia social':W.promocion,
  'Trabajo':W.trabajo,'Servicios urbanos':W.serv_urbanos,'Servicios económicos':W.economicos,
  'Común: población':0.10,'Común: superficie':0.05})
assert abs(WF.sum()-1)<1e-10
F=dict(pop=sh(pop),sup=sh(D.superficie_km2),pbg=sh(D.vab2022),e617=sh(D.pob_6a17),
       sup_edu=sh(D.asiste_o_asistio_superior),pers=sh(D.personal),urb=sh(D.gf_urb))
def necesidad(esc):
    # En Porto NBI son personas; IPMH experimental está tabulado sobre hogares.
    if esc=='NBI': priv=sh(D.nbi_personas_2022)
    elif esc=='IPMH': priv=sh(D.hogares*D.ipmh_patrimonial_total/100)
    elif esc=='NBI_HOGARES_PUENTE': priv=sh(D.nbi_hog_2022)
    else:raise ValueError(esc)
    # proxy de pobreza MONETARIA: hogares con privación corriente (NO es pobreza INDEC).
    pobreza_proxy=sh(D.hogares*D.ipmh_corriente_total/100)
    z=dict(F)
    z['priv']=priv;z['pobreza_proxy']=pobreza_proxy
    n={}
    n['Administración']=(F['pop']+F['sup']+F['pbg'])/3
    # Seguridad: CABA fija su gasto observado; justicia no identificada por separado.
    f=(F['pop']+F['sup']+F['pbg'])/3
    gs=WF['Seguridad']*D.G.sum();caba_g=float(D.loc['CABA','gf_seg'])
    assert gs>=caba_g
    seg=f.copy();seg.loc['CABA']=0
    seg=seg/seg.sum()*(gs-caba_g)/gs
    seg.loc['CABA']=caba_g/gs
    n['Seguridad']=seg
    n['Educación básica']=F['e617']
    n['Educación superior']=F['sup_edu']
    n['Educación resto']=(F['e617']+F['sup_edu'])/2
    n['Salud: atención']=(F['pop']+priv+pobreza_proxy)/3
    n['Salud: obras sociales']=F['pers']
    n['Agua y alcantarillado']=(F['pop']+priv+pobreza_proxy)/3
    # INMAT/CALMAT deficientes no disponible en fuentes adjuntas -> 3 factores, no afirmar réplica exacta.
    n['Vivienda y urbanismo']=(F['pop']+priv+pobreza_proxy)/3
    n['Promoción y asistencia social']=(priv+pobreza_proxy)/2
    n['Trabajo']=(priv+pobreza_proxy)/2
    n['Servicios urbanos']=F['urb']
    n['Servicios económicos']=(F['pop']+F['pbg'])/2
    n['Común: población']=F['pop'];n['Común: superficie']=F['sup']
    N=pd.DataFrame(n,index=D.index)
    assert np.allclose(N.sum(),1,rtol=0,atol=1e-10)
    nf=N.mul(WF,axis=1).sum(axis=1)*D.G.sum()
    assert np.isclose(nf.sum(),D.G.sum())
    return nf,N,z
# No puede atribuirse municipalización sólo a recaudación próxima a cero.
# DNAP registra delegación municipal de Automotor en nueve provincias.
# Se ajustan ocho que registran recaudación provincial cero en 2022.
# Córdoba se excluye del ajuste porque registra recaudación provincial positiva; requiere
# conciliar el impuesto provincial con las potestades y gravámenes municipales.
# No se excluye Inmobiliario completo: sólo se atribuye delegación del Urbano,
# sin desagregación jurídica homogénea del Rural en esta base.
MUNICIPALES_AUTOMOTOR=['CHACO','CHUBUT','CORRIENTES','FORMOSA','NEUQUEN','SALTA','SANTA CRUZ','TIERRA DEL FUEGO']
mun=pd.DataFrame(False,index=D.index,columns=TAXES)
for k in MUNICIPALES_AUTOMOTOR:
 assert float(D.loc[k,'automotor'])==0,('Automotor no nulo para',k)
 mun.loc[k,'automotor']=True

def capacidad(alpha=.5,srt_base=False,pbg_noagro=False,mun_mode=False):
    base_pbg=D.vab2022-D.vab_agro if pbg_noagro else D.vab2022
    alt=D.srt_masa_anual_2022 if srt_base else pop
    iibb_sh=alpha*sh(alt)+(1-alpha)*sh(base_pbg)
    bv={'iibb':iibb_sh,'inmob':sh(D.viv_particulares),'sellos':sh(D.vab2022),'automotor':sh(D.parque_automotor)}
    comp={}
    for k in TAXES:
        if mun_mode and k=='automotor':
            b=bv[k].mask(mun[k],0)
            comp[k]=D.loc[~mun[k],k].sum()*b/b.sum()
        else:
            comp[k]=D[k].sum()*bv[k]
    comp['regalias']=D.regalias
    components=pd.DataFrame(comp,index=D.index)
    cf=components.sum(axis=1)
    rp=D[TAXES].sum(axis=1)+D.regalias # sin otros, concordante con los 5 impuestos de Porto
    if mun_mode: rp=rp-D['automotor'].where(mun.automotor,0)
    assert np.isclose(cf.sum(),rp.sum(),rtol=1e-11)
    return cf,rp,components

def desigualdad(a,b,weights=None):
    gi=gini(a,weights);gd=gini(b,weights);c=conc(b,a,weights)
    return {'GIa':gi,'GId':gd,'Cda':c,'RS':gi-gd,'Igualador':gi-c,'Reordenamiento':gd-c}

def calc_tablas(esc,cf,rp,nf,components,alpha=.5):
    g=D.G;transfer=g-rp;df=nf-cf
    PC=lambda x:x/pop
    total_transfer=float(transfer.sum())
    t={}
    t['C01_necesidad_metodo']=pd.DataFrame({'Ponderación_2022_pct':WF*100})
    t['C02_gasto_necesidad']=pd.DataFrame({'G_real_pc':PC(g),'Necesidad_pc':PC(nf),'G_sobre_NF_pct':(g/nf-1)*100})
    taxseries=pd.Series({k:D[k].sum() for k in TAXES+['regalias']})
    t['C03_capacidad_metodo']=pd.DataFrame({'Peso_tributario_2022_pct':100*taxseries/taxseries.sum()})
    t['C04_capacidad_vs_real']=pd.DataFrame({'RP_real_pc':PC(rp),'CF_pc':PC(cf),'Esfuerzo_pct':100*rp/cf,
                                             'IIBB_real_pc':PC(D.iibb),'IIBB_capacidad_pc':PC(components.iibb),
                                             'Esfuerzo_IIBB_pct':100*D.iibb/components.iibb})
    dfreal=pd.DataFrame({'RP_real_pc':PC(rp),'Recursos_totales_igual_G_pc':PC(g),'Transferencia_residual_pc':PC(transfer),
                        'CF_pc':PC(cf),'NF_pc':PC(nf),'Disparidad_pc':PC(df)})
    t['C05_situacion_y_disparidad']=dfreal
    t['C06_brecha_real_vs_tecnica']=pd.DataFrame({'T_residual_menos_DF_pc':PC(transfer-df), 'RP_menos_CF_pc':PC(rp-cf),'G_menos_NF_pc':PC(g-nf)})
    arr={}
    for s,label in [(dfreal.RP_real_pc,'RP'),(dfreal.Recursos_totales_igual_G_pc,'G'),(dfreal.Transferencia_residual_pc,'T'),(dfreal.CF_pc,'CF'),(dfreal.NF_pc,'NF'),(dfreal.Disparidad_pc,'DF')]:
        arr[label]={'Media_simple':s.mean(),'Media_poblacional':np.average(s,weights=pop),
           'CV':s.std(ddof=1)/s.mean() if s.mean() else np.nan,'Min':s.min(),'Max':s.max()}
    t['C05b_estadisticos']=pd.DataFrame(arr).T
    t['C07_desigualdad_no_ponderada']=pd.DataFrame({'Real':desigualdad(PC(rp),PC(g)),
              'Capacidad_necesidad':desigualdad(PC(cf),PC(nf))})
    t['C08_desigualdad_poblacional']=pd.DataFrame({'Real':desigualdad(PC(rp),PC(g),pop),
              'Capacidad_necesidad':desigualdad(PC(cf),PC(nf),pop)})
    rk=lambda x:x.rank(method='first',ascending=True).astype(int)
    t['C09_reordenamientos']=pd.DataFrame({'RP_rango':rk(PC(rp)),'G_rango':rk(PC(g)),'G_menos_RP_rango':rk(PC(g))-rk(PC(rp)),
         'CF_rango':rk(PC(cf)),'NF_rango':rk(PC(nf)),'NF_menos_CF_rango':rk(PC(nf))-rk(PC(cf))})
    # Porto: disparidad de algunas provincias negativa, para reparto exige transferencias no negativas.
    dfpos=df.clip(lower=0)
    dsh=dfpos/dfpos.sum()
    # Adaptación Ley 20.221: fórmula del proyecto; proxy de brecha = inversa CF per capita.
    law=0.65*sh(pop)+0.25*sh(pop/(cf/pop))+0.10*sh(D.superficie_km2)
    tpc=pd.DataFrame({'Real_residual':PC(transfer),'Por_disparidad':PC(dsh*total_transfer),
       'Ley_20221_adaptada':PC(law*total_transfer)})
    share=pd.DataFrame({'Real_pct':100*sh(transfer),'Disparidad_pct':100*dsh,'Ley_20221_pct':100*law})
    t['C10_transferencias_participaciones']=pd.concat([share,tpc.div(total_transfer/pop.sum()).mul(100).add_suffix('_indice_pc')],axis=1)
    t['C11_transferencias_pc']=tpc
    years=[0,5,10]
    Tseries={str(y):transfer + (total_transfer*(1.03**y-1))*dsh for y in years}
    t['C12_transicion_montos']=pd.DataFrame(Tseries)
    t['C13_transicion_pc_indice']=pd.DataFrame({f'Anio_{y}':(Tseries[str(y)]/pop)/(Tseries[str(y)].sum()/pop.sum())*100 for y in years})
    for name,x in t.items():
      if name not in ('C01_necesidad_metodo','C03_capacidad_metodo','C05b_estadisticos','C07_desigualdad_no_ponderada','C08_desigualdad_poblacional'):
        x.index=D.nombre
    return t

all_results={}; all_tables={}
for esc in ['NBI','IPMH']:
    nf,N,Fz=necesidad(esc)
    cf,rp,comp=capacidad()
    tabs=calc_tablas(esc,cf,rp,nf,comp)
    all_results[esc]={'nf':nf,'NS':N,'cf':cf,'rp':rp,'comp':comp,'F':Fz}
    all_tables[esc]=tabs
# Punto de control empírico: puente NBI personas vs hogares (la diferencia de unidad también importa).
bridge_nf,_,_=necesidad('NBI_HOGARES_PUENTE')
# Curva de alpha 0..1 con paso 0,025 para revelar no linealidad de esfuerzo.
alphas=np.linspace(0,1,41)
curves=[]
for alpha in alphas:
 cf,rp,com=capacidad(alpha=float(alpha))
 for k in D.index:curves.append({'provincia':D.loc[k,'nombre'],'alpha_poblacion':alpha,'alpha_pbg':1-alpha,
    'esfuerzo_total_pct':100*rp.loc[k]/cf.loc[k],'esfuerzo_iibb_pct':100*D.loc[k,'iibb']/com.loc[k,'iibb']})
alpha_df=pd.DataFrame(curves)
# Sensibilidades IIBB sin corrección por municipalización (no confundir dimensiones)
scen={
 'Porto_poblacion_PBG_50_50':dict(alpha=.5),
 'Poblacion_25_PBG_75':dict(alpha=.25),
 'Poblacion_75_PBG_25':dict(alpha=.75),
 'PBG_sin_agro_50_50':dict(alpha=.5,pbg_noagro=True),
 'SRT_fiscal_PBG_50_50':dict(alpha=.5,srt_base=True),
}
sens=[]
for label,params in scen.items():
 cf,rp,_=capacidad(**params)
 for k in D.index:sens.append({'provincia':D.loc[k,'nombre'],'escenario_iibb':label,
 'esfuerzo_pct':100*rp.loc[k]/cf.loc[k],'cf_pc':cf.loc[k]/pop.loc[k]})
sens=pd.DataFrame(sens)
# Municipal por separado, un ejercicio normativamente limitado a ocho provincias y el impuesto automotor.
cf_mun,rp_mun,comp_mun=capacidad(mun_mode=True)
cf_nom,rp_nom,_=capacidad()
mun_table=pd.DataFrame({'provincia':D.nombre,'automotor_observado_pesos':D.automotor,'automotor_delegado_confirmado':mun.automotor,
  'esfuerzo_sin_ajuste_pct':100*rp_nom/cf_nom,'esfuerzo_municipal_parcial_pct':100*rp_mun/cf_mun,
  'cambio_pp':100*(rp_mun/cf_mun-rp_nom/cf_nom)})
# Auditorías: identidades y notas sobre diferencias fundamentales
checks=[]
for esc,r in all_results.items():
 checks += [{'prueba':f'{esc}: conserva masa de gasto','valor':r['nf'].sum()-D.G.sum(),'cumple':bool(np.isclose(r['nf'].sum(),D.G.sum()))},
            {'prueba':f'{esc}: conserva suma capacidad/recursos','valor':r['cf'].sum()-r['rp'].sum(),'cumple':bool(np.isclose(r['cf'].sum(),r['rp'].sum()))},
            {'prueba':f'{esc}: necesidad no negativa','valor':float(r['nf'].min()),'cumple':bool((r['nf']>0).all())},
            {'prueba':f'{esc}: cambio de capacidad con escenario de necesidad','valor':float((r['cf']-all_results['NBI']['cf']).abs().max()),'cumple':bool(np.allclose(r['cf'],all_results['NBI']['cf']))}]
assert all(x['cumple'] for x in checks)
compare=pd.DataFrame({'provincia':D.nombre,
 'esfuerzo_pct_comun':100*all_results['NBI']['rp']/all_results['NBI']['cf'],
 'NF_pc_NBI_personas':all_results['NBI']['nf']/pop,
 'NF_pc_NBI_hogares_puente':bridge_nf/pop,
 'NF_pc_IPMH_hogares':all_results['IPMH']['nf']/pop,
 'diferencia_NF_pct_IPMH_sobre_NBI':100*(all_results['IPMH']['nf']/all_results['NBI']['nf']-1),
 'transferencia_pct_NBI':100*all_tables['NBI']['C10_transferencias_participaciones']['Disparidad_pct'].values/100,
 'transferencia_pct_IPMH':100*all_tables['IPMH']['C10_transferencias_participaciones']['Disparidad_pct'].values/100})
compare['transferencia_pct_NBI']=all_results['NBI']['nf'].sub(all_results['NBI']['cf']).clip(lower=0).pipe(sh)*100
compare['transferencia_pct_IPMH']=all_results['IPMH']['nf'].sub(all_results['IPMH']['cf']).clip(lower=0).pipe(sh)*100
# Archivos tabulares interoperables y serializados para continuidad.
D.to_pickle(SAL/'datos_integrados.pkl')
pd.to_pickle(all_results,SAL/'resultados_2022.pkl')
pd.to_pickle(all_tables,SAL/'cuadros_2022.pkl')
for esc,tables in all_tables.items():
 folder=SAL/f'cuadros_{esc.lower()}';folder.mkdir(exist_ok=True)
 for name,t in tables.items():t.to_csv(folder/(name+'.csv'),encoding='utf-8-sig')
alpha_df.to_csv(SAL/'curva_alpha_24_provincias.csv',index=False,encoding='utf-8-sig')
sens.to_csv(SAL/'sensibilidad_iibb.csv',index=False,encoding='utf-8-sig')
mun_table.to_csv(SAL/'municipalizacion_parcial.csv',index=False,encoding='utf-8-sig')
compare.to_csv(SAL/'comparacion_NBI_IPMH.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(checks).to_csv(SAL/'auditoria_identidades.csv',index=False,encoding='utf-8-sig')
print('COMPARACION NEA NBI-IPMH:')
print(compare[compare.provincia.isin(['Formosa','Chaco','Corrientes','Misiones','Buenos Aires','CABA'])].round(3).to_string(index=False))
print('Sensibilidades alfa NEA:')
print(sens[sens.provincia.isin(['Formosa','Chaco','Corrientes','Misiones'])].pivot(index='provincia',columns='escenario_iibb',values='esfuerzo_pct').round(1).to_string())
print('REPRODUCCION: 24 jurisdicciones x 2 escenarios NBI-IPMH, 41 alfas y 5 escenarios IIBB; identidades OK.')
