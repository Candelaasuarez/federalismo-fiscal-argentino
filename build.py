import os
_AQUI=os.path.dirname(os.path.abspath(__file__))
DATOS=os.path.join(_AQUI,'..','..','datos')+os.sep
SALIDA=os.path.join(_AQUI,'..','..','salida')+os.sep
os.makedirs(SALIDA,exist_ok=True)
import pandas as pd, numpy as np, unicodedata, re
IN=DATOS
def key(s):
    s=str(s).strip()
    s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().upper()
    s=re.sub(r'\(.*?\)','',s).strip()
    s=s.replace('PROVINCIA DE ','')
    m={'CIUDAD AUTONOMA DE BUENOS AIRES':'CABA','CIUDAD DE BUENOS AIRES':'CABA','TIERRA DEL FUEGO, ANTARTIDA E ISLAS DEL ATLANTICO SUR':'TIERRA DEL FUEGO','RIO NEGRO':'RIO NEGRO'}
    s=re.sub(r'\s+',' ',s)
    return m.get(s,s)
NAMES={'BUENOS AIRES':'Buenos Aires','CABA':'CABA','CATAMARCA':'Catamarca','CHACO':'Chaco','CHUBUT':'Chubut','CORDOBA':'Córdoba','CORRIENTES':'Corrientes','ENTRE RIOS':'Entre Ríos','FORMOSA':'Formosa','JUJUY':'Jujuy','LA PAMPA':'La Pampa','LA RIOJA':'La Rioja','MENDOZA':'Mendoza','MISIONES':'Misiones','NEUQUEN':'Neuquén','RIO NEGRO':'Río Negro','SALTA':'Salta','SAN JUAN':'San Juan','SAN LUIS':'San Luis','SANTA CRUZ':'Santa Cruz','SANTA FE':'Santa Fe','SANTIAGO DEL ESTERO':'Santiago del Estero','TIERRA DEL FUEGO':'Tierra del Fuego','TUCUMAN':'Tucumán'}
K=list(NAMES)
D=pd.DataFrame(index=K)
# --- fiscal 2022 (BASE_MAESTRA)
b=pd.read_excel(DATOS+'BASE_MAESTRA_ANUAL_2011_2025.xlsx',sheet_name='BASE_MAESTRA'); b=b[b.anio==2022].copy(); b['k']=b.provincia.map(key); b=b.set_index('k')
f={'iibb':'TOP_top_ingresos_brutos','inmob':'TOP_top_inmobiliario','sellos':'TOP_top_sellos','automotor':'TOP_top_automotor','otros_trib':'TOP_top_otros','top_total':'TOP_top_total_publicado',
   'regalias':'APNF_regalias','trib_nac':'APNF_tributarios_nacionales','transf_cte':'APNF_transferencias_corrientes_ingreso','transf_k':'APNF_transferencias_capital_ingreso',
   'ing_tot':'APNF_ingresos_totales','gasto_tot':'APNF_gastos_totales','contrib_ss':'APNF_contribuciones_seguridad_social','prest_ss':'APNF_prestaciones_seguridad_social','personal':'APNF_gastos_personal','intereses':'APNF_gastos_intereses',
   'gf_admin':'GF_gasto_administracion_gubernamental','gf_seg':'GF_gasto_servicios_seguridad','gf_salud':'GF_gasto_salud','gf_promo':'GF_gasto_promocion_asistencia_social','gf_segsoc':'GF_gasto_seguridad_social','gf_educ':'GF_gasto_educacion_cultura','gf_cyt':'GF_gasto_ciencia_tecnica','gf_trab':'GF_gasto_trabajo','gf_viv':'GF_gasto_vivienda_urbanismo','gf_agua':'GF_gasto_agua_alcantarillado','gf_urb':'GF_gasto_otros_servicios_urbanos','gf_eco':'GF_gasto_servicios_economicos','gf_deuda':'GF_gasto_deuda_publica','gf_tot':'GF_gasto_total_ff'}
for k,v in f.items(): D[k]=b[v]*1e6   # millones -> pesos
# --- population
r=pd.read_excel(IN+'c2022_tp_c_resumen.xlsx',header=None).iloc[5:29,[0,1,2]]
r.columns=['j','pob_total','pob_vp']; r['k']=r.j.map(key); D=D.join(r.set_index('k')[['pob_total','pob_vp']])
# --- census base (education, viviendas, ipmh, combustibles)
cb=pd.read_excel(IN+'base_provincial_censo2022.xlsx',sheet_name='BASE_PROVINCIAL'); cb=cb[cb.provincia!='Total país']; cb['k']=cb.provincia.map(key)
cols=['pob_6a17','pob_18a24','asiste_o_asistio_superior','asiste_superior','asistio_superior','viv_total','viv_particulares','ipmh_incidencia','ipmh_patrimonial_total','ipmh_corriente_total','comb_publico_total_m3','comb_mercado_total_m3']
D=D.join(cb.set_index('k')[cols])
# --- hogares
h=pd.read_excel(IN+'c2022_tp_vivienda_c2.xlsx',header=None).iloc[6:32,[0,1,2,3]]
h.columns=['c','j','viv_ocup','hogares']; h=h[h.c.notna() & (h.c.astype(str).str.strip()!='')]; h['k']=h.j.map(key)
D=D.join(h.set_index('k')[['hogares']])
# --- parque, SIPA
pa=pd.read_excel(IN+'parque_automotor_provincias_diciembre_2022.xlsx',sheet_name='Panel_automotor'); pa['k']=pa.provincia.map(key); D=D.join(pa.set_index('k')[['parque_automotor']])
s=pd.read_excel(IN+'empleo_salario_provincias_2022.xlsx',sheet_name='Panel_empleo_salario'); s['k']=s.provincia.map(key)
D=D.join(s.set_index('k')[['empleo_privado_registrado','salario_bruto_promedio_pesos']])
D['masa_salarial']=D.empleo_privado_registrado*D.salario_bruto_promedio_pesos
# --- energia (21 jurisdicciones)
e=pd.read_excel(IN+'demanda_energia_provincias_2022.xlsx',sheet_name='Panel_demanda_2022'); e['k']=e.provincia.map(key)
D=D.join(e.set_index('k')[['demanda_electrica_gwh']].apply(pd.to_numeric,errors='coerce'))
# --- VAB CEPAL 2022 (precios 2004)
v=pd.read_excel(IN+'Jurisdiccion_52sectores_1.xlsx',sheet_name='VABpb',header=None)
hdr=v.iloc[5].tolist(); col22=hdr.index(2022)
vv=v.iloc[6:31,[1,col22]]; vv.columns=['j','vab2022']; vv=vv[vv.j.notna()]
print(vv.to_string())
vv['k']=vv.j.map(key); D=D.join(vv.set_index('k')[['vab2022']])
# sector detail: primary sectors
xl=pd.ExcelFile(IN+'Jurisdiccion_52sectores_1.xlsx')
prim={}
for sh in xl.sheet_names[1:]:
    t=pd.read_excel(xl,sheet_name=sh,header=None)
    k=key(t.iloc[1,1]) if pd.notna(t.iloc[1,1]) else sh
    hdr=t.iloc[5].tolist(); c=hdr.index(2022)
    sec=t.iloc[6:,[1,c]].dropna(subset=[1]); sec.columns=[0,c]
    p=sec[sec[0].astype(str).str.match(r'^(Agricultura|Silvicultura|Pesca)')][c].sum()
    tot=sec[sec[0].astype(str).str.contains('VAB a precios')][c]
    prim[k]=(p, tot.iloc[0] if len(tot) else np.nan, sh)
pr=pd.DataFrame(prim,index=['vab_agro','vab_tot_sheet','sheet']).T
print(pr)
D=D.join(pr[['vab_agro','vab_tot_sheet']].apply(pd.to_numeric))
# --- superficie (INDEC, km2); TdF: Isla Grande sector argentino
sup={'BUENOS AIRES':307571,'CABA':200,'CATAMARCA':102602,'CHACO':99633,'CHUBUT':224686,'CORDOBA':165321,'CORRIENTES':88199,'ENTRE RIOS':78781,'FORMOSA':72066,'JUJUY':53219,'LA PAMPA':143440,'LA RIOJA':89680,'MENDOZA':148827,'MISIONES':29801,'NEUQUEN':94078,'RIO NEGRO':203013,'SALTA':155488,'SAN JUAN':89651,'SAN LUIS':76748,'SANTA CRUZ':243943,'SANTA FE':133007,'SANTIAGO DEL ESTERO':136351,'TIERRA DEL FUEGO':21571,'TUCUMAN':22524}
D['superficie_km2']=pd.Series(sup)
D['nombre']=pd.Series(NAMES)
D['nea']=D.index.isin(['CHACO','CORRIENTES','FORMOSA','MISIONES'])
print(D.isna().sum()[D.isna().sum()>0])
D.to_pickle(SALIDA+'base2022.pkl')
print(D[['pob_total','hogares','vab2022','vab_agro','parque_automotor','iibb','gf_tot']].head(30))
