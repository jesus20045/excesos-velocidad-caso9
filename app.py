"""Caso 9 - Clústeres espaciales de excesos de velocidad (SUTRAN). Misma lógica del notebook de Colab."""
import glob, time, unicodedata
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import haversine_distances
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="Excesos de velocidad - Caso 9", page_icon="🚓", layout="wide")
R_T = 6371.0088
COLORES = {"Crítica": "#e63946", "No crítica": "#4895ef"}

def a_esfera(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)])

def asignar_clase(etiq, y):
    return {c: int(y[etiq == c].mean() >= y.mean()) for c in np.unique(etiq)}

def centroides_3d(X3, etiq):
    out = {}
    for c in np.unique(etiq):
        v = X3[etiq == c].mean(axis=0)
        out[c] = v / np.linalg.norm(v)
    return out

def pred_por_centroides(X3, cents, mapa):
    ks = list(cents)
    C = np.vstack([cents[k] for k in ks])
    return np.array([mapa[ks[i]] for i in np.argmax(X3 @ C.T, axis=1)])

@st.cache_data(show_spinner="Leyendo el dataset...")
def cargar(ruta):
    raw = pd.read_csv(ruta, sep=";", encoding="latin-1")
    df = raw.copy()
    df["EXCESO_KMH"] = df.VELOCIDAD_DETECTADA - df.LIMITE_VELOCIDAD
    df = df.drop_duplicates()
    df = df[df.EXCESO_KMH > 0].copy()
    df["FECHA"] = pd.to_datetime(df.FECHA_PAPELETA.astype(str), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["FECHA"])
    df["MES"] = df.FECHA.dt.month
    df["DIA_SEMANA"] = df.FECHA.dt.dayofweek
    df["EXCESO_PCT"] = df.EXCESO_KMH / df.LIMITE_VELOCIDAD * 100
    df["LAT_C"] = df.LATITUD.round(3)
    df["LON_C"] = df.LONGITUD.round(3)
    celdas = (df.groupby(["LAT_C", "LON_C"])
              .agg(n_det=("EXCESO_KMH", "size"), exceso_medio=("EXCESO_KMH", "mean"),
                   exceso_pct_medio=("EXCESO_PCT", "mean"), limite=("LIMITE_VELOCIDAD", "median"),
                   carretera=("CARRETERA", lambda s: s.mode().iat[0]),
                   region=("REGION", lambda s: s.mode().iat[0])).reset_index())
    cf = celdas[celdas.n_det >= 3].copy()
    umbral = cf.exceso_pct_medio.quantile(0.75)
    cf["RIESGO_ALTO"] = (cf.exceso_pct_medio >= umbral).astype(int)
    info = pd.DataFrame({"Campo": raw.columns, "Tipo": raw.dtypes.astype(str).values, "Nulos": raw.isna().sum().values})
    dup = int(raw.drop(columns="NRO_DETECCION").duplicated().sum())
    return raw.head(20), raw.shape, info, dup, df, len(celdas), cf, umbral

@st.cache_resource(show_spinner="Entrenando K-Means, AGNES y KNN...")
def entrenar(cf):
    y = cf.RIESGO_ALTO.values
    ll = cf[["LAT_C", "LON_C"]].values
    rad, sph = np.radians(ll), a_esfera(ll[:, 0], ll[:, 1])
    tr, te = train_test_split(np.arange(len(ll)), test_size=0.3, stratify=y, random_state=42)
    K = 15
    m = {}
    t0 = time.perf_counter(); km = KMeans(K, n_init=10, random_state=42).fit(sph[tr]); t_km = time.perf_counter()-t0
    map_km = asignar_clase(km.labels_, y[tr])
    m["K-Means (K=15)"] = (lambda p: np.array([map_km[c] for c in km.predict(a_esfera(p[:, 0], p[:, 1]))]), t_km, "Medio")
    sub = np.random.default_rng(42).choice(tr, size=min(8000, len(tr)), replace=False)
    t0 = time.perf_counter()
    et = fcluster(linkage(squareform(haversine_distances(rad[sub]), checks=False), method="average"), K, criterion="maxclust")
    t_ag = time.perf_counter()-t0
    map_ag, cents = asignar_clase(et, y[sub]), centroides_3d(sph[sub], et)
    m["AGNES (K=15)"] = (lambda p: pred_por_centroides(a_esfera(p[:, 0], p[:, 1]), cents, map_ag), t_ag, "Alto")
    t0 = time.perf_counter()
    knn = KNeighborsClassifier(1, metric="haversine", algorithm="ball_tree").fit(rad[tr], y[tr]); t_kn = time.perf_counter()-t0
    m["KNN Haversine (k=1)"] = (lambda p: knn.predict(np.radians(p)), t_kn, "Medio")
    filas, mats = [], {}
    for n, (f, tf, ex) in m.items():
        t0 = time.perf_counter(); yp = f(ll[te]); ti = time.perf_counter()-t0
        filas.append({"Modelo": n, "Accuracy": accuracy_score(y[te], yp), "Precisión": precision_score(y[te], yp, zero_division=0),
                      "Recall": recall_score(y[te], yp, zero_division=0), "F1-Score": f1_score(y[te], yp, zero_division=0),
                      "T. entrenamiento (s)": tf, "T. inferencia (s)": ti, "Explicabilidad": ex})
        mats[n] = confusion_matrix(y[te], yp, labels=[0, 1])
    return m, pd.DataFrame(filas), mats, km, tr, te

def evaluar_tres(ll_tr, y_tr, ll_te, y_te, seed=42):
    out = {}
    X_tr, X_te = a_esfera(ll_tr[:, 0], ll_tr[:, 1]), a_esfera(ll_te[:, 0], ll_te[:, 1])
    km = KMeans(15, n_init=10, random_state=seed).fit(X_tr)
    mp = asignar_clase(km.labels_, y_tr)
    out["K-Means"] = f1_score(y_te, [mp[c] for c in km.predict(X_te)], zero_division=0)
    sub = np.random.default_rng(seed).choice(len(ll_tr), size=min(3000, len(ll_tr)), replace=False)
    et = fcluster(linkage(squareform(haversine_distances(np.radians(ll_tr[sub])), checks=False), method="average"), 15, criterion="maxclust")
    out["AGNES"] = f1_score(y_te, pred_por_centroides(X_te, centroides_3d(X_tr[sub], et), asignar_clase(et, y_tr[sub])), zero_division=0)
    kn = KNeighborsClassifier(1, metric="haversine", algorithm="ball_tree").fit(np.radians(ll_tr), y_tr)
    out["KNN"] = f1_score(y_te, kn.predict(np.radians(ll_te)), zero_division=0)
    return out

def degradar(coords, frac, modo, rg):
    c = coords.copy()
    m = rg.random(len(c)) < frac
    if modo == "Ruido en el GPS":
        c[m] += rg.normal(0, 0.5, size=(m.sum(), 2))
    else:
        c[m] = c[~m].mean(axis=0)
    return c

@st.cache_data(show_spinner="Simulando fallos (tarda un poco la primera vez)...")
def robustez(cf):
    y, ll = cf.RIESGO_ALTO.values, cf[["LAT_C", "LON_C"]].values
    tr, te = train_test_split(np.arange(len(ll)), test_size=0.3, stratify=y, random_state=42)
    filas = []
    for modo in ["Ruido en el GPS", "Coordenadas perdidas"]:
        for f in [0, .1, .2, .3, .4, .5]:
            for rep in range(3):
                rg = np.random.default_rng(100+rep)
                a, b = degradar(ll[tr], f, modo, rg), degradar(ll[te], f, modo, rg)
                for k, v in evaluar_tres(a, y[tr], b, y[te], rep).items():
                    filas.append({"Falla": modo, "% afectado": int(f*100), "Modelo": k, "F1": v})
    sens = pd.DataFrame(filas).groupby(["Falla", "% afectado", "Modelo"], as_index=False).F1.mean()
    dom = []
    for c in cf.carretera.value_counts().index:
        t = np.where(cf.carretera.values == c)[0]; e = np.where(cf.carretera.values != c)[0]
        if len(t) < 30 or y[t].sum() < 5 or len(e) < 30:
            continue
        dom.append({"Carretera de prueba": c, "Celdas": len(t), "% críticas": round(y[t].mean()*100, 1), **evaluar_tres(ll[e], y[e], ll[t], y[t])})
    return sens, pd.DataFrame(dom)

@st.cache_data(show_spinner="Leyendo datos de 2022...")
def comparar_2022(ruta, df):
    b = pd.read_excel(ruta)
    b["P"] = (b.VELOCIDAD_DETECTADA - b.VELOCIDAD_FISCALIZADA) / b.VELOCIDAD_FISCALIZADA * 100
    norm = lambda s: "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn").upper().strip()
    a = df.assign(R=df.REGION.map(norm)).groupby("R").EXCESO_PCT.mean().rename("Exceso % 2019-2021")
    c = b.assign(R=b.DEPARTAMENTO.map(norm)).groupby("R").P.mean().rename("Exceso % 2022")
    return pd.concat([a, c], axis=1, join="inner").round(2)

def mapa_puntos(d, alto=520, **kw):
    fig = px.scatter_map(d, lat="LAT_C", lon="LON_C", map_style="open-street-map", height=alto, **kw)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    return fig

# ---------------------------------------------------------------- interfaz
st.title("🚓 Clústeres espaciales de excesos de velocidad en la Red Vial Nacional")
st.caption("Caso 9 · Datos abiertos de SUTRAN (cinemómetros) · K-Means, AGNES y KNN con distancia de Haversine · "
           "Proyecto académico: **no reemplaza** la evaluación técnica de SUTRAN.")

csvs = sorted(glob.glob("*2019-2021*.csv")) or sorted(glob.glob("*.csv"))
if not csvs:
    st.error("Falta el archivo **Base CNM Datos Abiertos 2019-2021.csv**. Súbelo a la misma carpeta (o repositorio) que app.py.")
    st.stop()
head, shape, info, dup, df, n_celdas, cf, umbral = cargar(csvs[0])
modelos, tabla, mats, km, tr, te = entrenar(cf)
cf_v = cf.assign(Zona=np.where(cf.RIESGO_ALTO == 1, "Crítica", "No crítica"))

t0_, t1, t2, t3, t4 = st.tabs(["📍 Evaluar un punto", "🧹 Fase 1 · Datos", "📊 Fase 2 · Modelos", "⚠️ Fase 3 · Robustez", "✅ Fase 4 · Decisión"])

with t0_:
    st.subheader("¿Este punto de la carretera es una zona crítica?")
    top = cf[cf.RIESGO_ALTO == 1].nlargest(5, "n_det")
    ej = {f"{r.carretera} ({r.region}) · {r.n_det:,} detecciones": (r.LAT_C, r.LON_C) for r in top.itertuples()}
    ej |= {"Prueba de fallo: Madrid, España": (40.42, -3.70), "Prueba de fallo: GPS en cero": (0.0, 0.0),
           "Prueba de fallo: Océano Pacífico": (-12.0, -90.0)}
    izq, der = st.columns([1, 2])
    with izq:
        sel = st.selectbox("Elige un ejemplo", list(ej))
        lat = st.number_input("Latitud", -90.0, 90.0, float(ej[sel][0]), 0.01, format="%.3f", key=f"lat{sel}")
        lon = st.number_input("Longitud", -180.0, 180.0, float(ej[sel][1]), 0.01, format="%.3f", key=f"lon{sel}")
        validar = st.toggle("Validador de coordenadas (propuesto en la Fase 4)", value=True)
        p = np.array([[lat, lon]])
        dist = haversine_distances(np.radians(p), np.radians(cf[["LAT_C", "LON_C"]].values))[0] * R_T
        i = dist.argmin(); v = cf.iloc[i]
        en_peru = -18.5 <= lat <= 0.1 and -81.5 <= lon <= -68.5
        if validar and (not en_peru or dist[i] > 25):
            st.warning(f"**Entrada rechazada.** " + ("Las coordenadas están fuera del Perú." if not en_peru else
                       f"El punto está a {dist[i]:,.0f} km de la zona monitoreada más cercana (máximo 25 km)."))
        else:
            res = {n: f(p)[0] for n, (f, _, _) in modelos.items()}
            if res["KNN Haversine (k=1)"]:
                st.error("### 🔴 Zona crítica\nSegún KNN, el modelo elegido")
            else:
                st.success("### 🔵 Zona no crítica\nSegún KNN, el modelo elegido")
            for n, r in res.items():
                st.write(f"**{n}:** {'🔴 Crítica' if r else '🔵 No crítica'}")
            st.caption(f"Celda histórica más cercana: {v.carretera}, {v.region}, a {dist[i]:,.1f} km · {v.n_det:,} detecciones · "
                       f"límite {v.limite:.0f} km/h · exceso medio {v.exceso_pct_medio:.1f}%")
            if not validar and (not en_peru or dist[i] > 25):
                st.info("Sin validador, los modelos responden igual aunque el dato no tenga sentido. Esta es la falla silenciosa de la Fase 3.")
    with der:
        fig = mapa_puntos(cf_v, color="Zona", color_discrete_map=COLORES, hover_data=["carretera", "region", "n_det"])
        fig.add_trace(go.Scattermap(lat=[lat], lon=[lon], mode="markers", marker=dict(size=20, color="#ffb703"), name="Tu punto"))
        fig.update_layout(map=dict(center=dict(lat=lat if en_peru else -10, lon=lon if en_peru else -75), zoom=7 if en_peru else 4))
        st.plotly_chart(fig)

with t1:
    st.subheader("Fase 1 · Preprocesamiento del dataset")
    c = st.columns(4)
    c[0].metric("Registros", f"{shape[0]:,}"); c[1].metric("Columnas", shape[1])
    c[2].metric("Celdas útiles (~110 m)", f"{len(cf):,}", f"de {n_celdas:,}", delta_color="off")
    c[3].metric("Umbral zona crítica", f"{umbral:.2f}%")
    a, b = st.columns([3, 2])
    a.markdown("**Muestra del dataset original**"); a.dataframe(head, hide_index=True)
    b.markdown("**Campos, tipos y nulos**"); b.dataframe(info, hide_index=True)
    st.markdown(f"""**Estrategia de limpieza**
- Se conservan excesos mayores a 0 y fechas válidas, y se crean exceso en km/h, exceso %, mes y día.
- Hay {dup:,} filas repetidas sin contar el ID. No se eliminan porque sin la hora no se puede saber si son el mismo vehículo.
- **Datos dispersos:** las detecciones se agrupan en celdas de ~110 m y se descartan las que tienen menos de 3.
- **Zona crítica:** 25% de celdas con mayor exceso porcentual promedio.
- El dataset no trae la hora, por eso el patrón temporal se analiza por día y por mes.""")
    a, b = st.columns(2)
    cols = ["LATITUD", "LONGITUD", "LIMITE_VELOCIDAD", "VELOCIDAD_DETECTADA", "EXCESO_KMH", "EXCESO_PCT", "MES", "DIA_SEMANA"]
    a.plotly_chart(px.imshow(df[cols].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Matriz de correlación", height=520))
    b.plotly_chart(px.histogram(df.EXCESO_KMH, nbins=60, title="Distribución del exceso (km/h)", height=520).update_layout(showlegend=False, xaxis_title="km/h", yaxis_title="Detecciones"))
    a, b = st.columns(2)
    d = df.DIA_SEMANA.value_counts().sort_index()
    a.plotly_chart(px.bar(x=[["Lun","Mar","Mié","Jue","Vie","Sáb","Dom"][j] for j in d.index], y=d.values, title="Detecciones por día", labels={"x": "", "y": "Detecciones"}))
    mth = df.set_index("FECHA").resample("MS").size().replace(0, np.nan)
    b.plotly_chart(px.line(x=mth.index, y=mth.values, markers=True, title="Detecciones por mes (los cortes son meses sin datos)", labels={"x": "", "y": "Detecciones"}))
    st.markdown("""**Escalado diferencial:** K-Means trabaja con las coordenadas proyectadas a una esfera 3D, porque promedia puntos. 
AGNES y KNN trabajan en radianes con distancia de Haversine, porque dependen directamente de la distancia.""")

with t2:
    st.subheader(f"Fase 2 · Cuadro comparativo de rendimiento sistémico (conjunto de prueba, n = {len(te)})")
    st.dataframe(tabla.style.format({k: "{:.4f}" for k in tabla.columns[1:-1]}), hide_index=True)
    st.caption("Los tiempos se miden en el servidor donde corre la app, así que varían respecto a los de Colab.")
    for col, (n, mt) in zip(st.columns(3), mats.items()):
        col.plotly_chart(px.imshow(mt, text_auto=True, x=["No crítica", "Crítica"], y=["No crítica", "Crítica"], color_continuous_scale="Blues", labels=dict(x="Predicho", y="Real"), title=n).update_coloraxes(showscale=False))
    st.markdown("#### Clústeres encontrados por K-Means")
    st.plotly_chart(mapa_puntos(cf.assign(Clúster=km.predict(a_esfera(cf.LAT_C.values, cf.LON_C.values)).astype(str)), color="Clúster", zoom=4, center=dict(lat=-11, lon=-75)))
    st.markdown("#### Puntos prioritarios para control o rediseño")
    t10 = cf[cf.RIESGO_ALTO == 1].nlargest(10, "n_det")[["carretera", "region", "LAT_C", "LON_C", "n_det", "limite", "exceso_pct_medio"]]
    t10.columns = ["Carretera", "Región", "Latitud", "Longitud", "Detecciones", "Límite", "Exceso medio %"]
    st.dataframe(t10.round(2), hide_index=True)
    st.markdown("#### Giro de ingeniería: Euclidiana vs. Haversine")
    lats = [4, 9, 12, 17, 60]
    hv = [haversine_distances(np.radians([[x, 0]]), np.radians([[x, 1]]))[0, 0]*R_T for x in lats]
    st.dataframe(pd.DataFrame({"Latitud": ["4° S", "9° S", "12° S", "17° S", "60° (referencia)"], "1° Euclidiana (km)": 111.195, "1° Haversine (km)": np.round(hv, 2), "Sobreestimación %": np.round((111.195/np.array(hv)-1)*100, 2)}), hide_index=True)
    st.write("La Euclidiana asume que un grado de longitud mide siempre lo mismo, pero se acorta al alejarse del ecuador. En Perú el error es moderado, pero existe; Haversine lo corrige.")
    xl = glob.glob("*2022*.xlsx")
    if xl:
        comp = comparar_2022(xl[0], df)
        st.markdown("#### Validación con 2022")
        st.dataframe(comp)
        if len(comp) >= 4:
            s = spearmanr(comp.iloc[:, 0], comp.iloc[:, 1])
            st.write(f"Correlación de Spearman entre ambos rankings: **{s.statistic:.3f}** (p = {s.pvalue:.3f})")

with t3:
    st.subheader("Fase 3 · Análisis de perturbación y robustez")
    sens, dom = robustez(cf)
    for col, modo in zip(st.columns(2), ["Ruido en el GPS", "Coordenadas perdidas"]):
        fig = px.line(sens[sens.Falla == modo], x="% afectado", y="F1", color="Modelo", markers=True, title=modo)
        fig.add_vline(x=30, line_dash="dash")
        col.plotly_chart(fig)
    pv = sens[sens["% afectado"].isin([0, 30])].pivot_table(index=["Falla", "Modelo"], columns="% afectado", values="F1")
    pv["Caída %"] = (pv[0]-pv[30])/pv[0]*100
    pv.columns = ["F1 base", "F1 con 30% dañado", "Caída %"]
    st.markdown("#### ¿Cuál colapsa primero con el 30% de la variable principal dañada?")
    st.dataframe(pv.round(3))
    for modo in ["Coordenadas perdidas", "Ruido en el GPS"]:
        s = pv.loc[modo]["Caída %"]
        st.write(f"**{modo}:** el que más cae es **{s.idxmax()}** ({s.max():.1f}%) y el más estable es **{s.idxmin()}** ({s.min():.1f}%).")
    if len(dom):
        st.markdown("#### Entrenar sin una carretera y probar en ella (F1)")
        st.dataframe(dom.round(3), hide_index=True)
        st.write("El desempeño se desploma en varias vías: los modelos aprenden ubicaciones conocidas y no deben usarse en carreteras nuevas sin reentrenar.")
    st.markdown("#### Datos inválidos, sin validador")
    pr = {"Madrid, España": (40.42, -3.70), "Océano Pacífico": (-12, -90), "GPS en cero": (0, 0), "Lat/lon invertidas": (-77.3, -11.4)}
    st.dataframe(pd.DataFrame([{"Entrada": k, **{n: "🔴 Crítica" if f(np.array([c], float))[0] else "🔵 No crítica" for n, (f, _, _) in modelos.items()}} for k, c in pr.items()]), hide_index=True)
    st.write("Ningún modelo avisa que el dato no tiene sentido. Puedes probarlo en la pestaña **Evaluar un punto** apagando el validador.")

with t4:
    st.subheader("Fase 4 · Conclusiones y decisiones de arquitectura")
    st.markdown("""**Modelo elegido: KNN con distancia de Haversine**, como apoyo para priorizar puntos en los corredores ya monitoreados. Tiene el mejor F1 de los tres algoritmos asignados.

**Arquitectura propuesta**
1. Validar que la coordenada esté en el Perú y cerca de la zona monitoreada.
2. Clasificar con KNN y mostrar la celda histórica en la que se basa.
3. Un analista de SUTRAN revisa y decide la intervención.
4. Monitorear el F1 y reentrenar al incorporar nuevas vías.

**Viabilidad**
- **Presupuesto:** librerías de código abierto. El costo está en integración, mantenimiento y personal.
- **Hardware:** funciona sin GPU. AGNES escala peor porque su matriz de distancias crece con el cuadrado de los puntos.
- **Legal:** el dataset no identifica conductores. Si se cruzara con placas o nombres aplicaría la Ley N.° 29733. No sirve como prueba para sancionar.
- **Ética:** solo hay detecciones donde hay cinemómetros. Se debe complementar con siniestralidad y rotar equipos para no dejar vías invisibles.

**Limitaciones:** no hay hora de la infracción, el 2022 no trae coordenadas, el umbral de riesgo se calculó antes de la partición y la partición aleatoria favorece a KNN por la cercanía entre celdas.""")
