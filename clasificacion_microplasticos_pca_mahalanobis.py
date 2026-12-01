#  Clasificacion de microplasticos en espectros FTIR (PCA + Mahalanobis)
#  Autora: Alma Victoria Avelino Perez (INAOE, 2026)
#  Codigo asociado a la tesis de maestria "Microplasticos en placenta:
#  un enfoque multivariado basado en espectroscopia FTIR"
#
#  El orden sigue el diagrama de flujo de la metodologia:
#    Parte 1  Biblioteca de referencia y PCA
#    Parte 2  Proyeccion de las muestras biologicas
#    Parte 3  Clasificacion por distancia de Mahalanobis
#    Parte 4  Comparacion con distancia euclidiana
#    Parte 5  Visualizaciones

# 0. Importaciones y funciones auxiliares

from google.colab import files
import io
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from scipy.stats import chi2
 
 
def mahalanobis(x, mu, Sigma_inv):
    """Distancia de Mahalanobis de x al centroide mu (covarianza inversa Sigma_inv)."""
    diff = x - mu
    return np.sqrt(diff @ Sigma_inv @ diff)
 
 
def euclidiana(x, mu):
    """Distancia euclidiana de x al centroide mu."""
    return np.linalg.norm(x - mu)
 
 
def elipsoide_3d(centroide, Sigma, n_puntos=30, radio_mahal=1.0):
    """Superficie de un elipsoide de iso-distancia de Mahalanobis en 3D.
    radio_mahal=1.0 -> 1 sigma. Para un nivel chi2: np.sqrt(chi2.ppf(p, df=3))."""
    u = np.linspace(0, 2 * np.pi, n_puntos)
    v = np.linspace(0, np.pi, n_puntos)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    esfera = np.stack([xs.ravel(), ys.ravel(), zs.ravel()])   # esfera unitaria (3, N)
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.clip(vals, 0, None)
    elip = radio_mahal * ((vecs @ np.diag(np.sqrt(vals))) @ esfera)
    X = elip[0].reshape(xs.shape) + centroide[0]
    Y = elip[1].reshape(xs.shape) + centroide[1]
    Z = elip[2].reshape(xs.shape) + centroide[2]
    return X, Y, Z
 
 
def esfera_3d(centroide, radio, n_puntos=30):
    """Superficie de una esfera en 3D (para la comparacion con distancia euclidiana)."""
    u = np.linspace(0, 2 * np.pi, n_puntos)
    v = np.linspace(0, np.pi, n_puntos)
    x = radio * np.outer(np.cos(u), np.sin(v)) + centroide[0]
    y = radio * np.outer(np.sin(u), np.sin(v)) + centroide[1]
    z = radio * np.outer(np.ones_like(u), np.cos(v)) + centroide[2]
    return x, y, z
 
 

#  PARTE 1 - BIBLIOTECA DE REFERENCIA Y PCA

 
# 1.1 Cargar espectros de referencia (Excel; 1a columna = numero de onda)
print("Sube tu archivo Excel de referencias")
uploaded = files.upload()
excel_name = list(uploaded.keys())[0]
print(f"Archivo recibido: {excel_name}")
 
df = pd.read_excel(io.BytesIO(uploaded[excel_name]), decimal=',')   # coma como decimal
 
freq = pd.to_numeric(df.iloc[:, 0], errors='coerce').to_numpy()     # eje X (numero de onda)
spectra_df = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
sample_names = [str(c) for c in spectra_df.columns]
 
if np.isnan(freq).any():
    raise ValueError("La primera columna contiene valores no numericos o vacios.")
if spectra_df.isna().any().any():
    bad = spectra_df.columns[spectra_df.isna().any()].tolist()
    raise ValueError(f"Columnas con valores no numericos o vacios: {bad}")
 
spectra = spectra_df.to_numpy(dtype=float)   # filas = puntos, columnas = muestras
print(f"Puntos espectrales: {spectra.shape[0]} | muestras: {spectra.shape[1]}")
 
# Grupo (polimero) de cada muestra, tomado del final del nombre de la columna
groups = [re.split(r'[-_\s]+', str(n))[-1] for n in sample_names]
unique_groups = list(pd.unique(groups))
print("Grupos detectados:", unique_groups)
 
 
# 1.2 Preprocesamiento: normalizacion min-max por muestra
#     (la correccion de linea base se hace antes, en Spectragryph)
mins = spectra.min(axis=0)
maxs = spectra.max(axis=0)
ranges = maxs - mins
ranges[ranges == 0] = np.finfo(float).eps
spectra_norm = (spectra - mins) / ranges
 
 
# 1.3 PCA sobre las referencias
#     sklearn lo resuelve por SVD de la matriz de datos centrada -> matriz de covarianza
X = spectra_norm.T          # filas = muestras, columnas = variables espectrales
pca = PCA()
scores = pca.fit_transform(X)
coeff = pca.components_.T           # loadings
latent = pca.explained_variance_
explained = pca.explained_variance_ratio_ * 100
 
# Correccion de signo para coincidir con Origin (opcional). Es matematicamente
# valida siempre que loading y score se inviertan juntos. Descomentar si se requiere.
# for k in range(coeff.shape[1]):
#     if coeff[:, k].mean() < 0:
#         coeff[:, k] *= -1
#         scores[:, k] *= -1
 
print("Varianza explicada:")
for i in range(min(10, len(explained))):
    print(f"  PC{i+1}: {explained[i]:.4f}%")
 
 
# 1.4 Estandarizacion de scores (equivale a "Standardize Scores" de OriginPro)
#     Solo reescala los ejes para graficar/comparar; NO altera la varianza explicada.
std_ref = scores.std(axis=0)
scores_plot = scores / std_ref
 
 
# 1.5 Exportar resultados del PCA (respaldo y comparacion con Origin)
scores_df = pd.DataFrame(scores, columns=[f'PC{i+1}' for i in range(scores.shape[1])])
scores_df.insert(0, 'Sample', sample_names)
scores_df.insert(1, 'Group', groups)
 
scores_std_df = pd.DataFrame(scores_plot, columns=[f'PC{i+1}' for i in range(scores_plot.shape[1])])
scores_std_df.insert(0, 'Sample', sample_names)
scores_std_df.insert(1, 'Group', groups)
 
loadings_df = pd.DataFrame(coeff, columns=[f'PC{i+1}' for i in range(coeff.shape[1])])
loadings_df.insert(0, 'Wavenumber', freq)
 
summary_df = pd.DataFrame({'PC': np.arange(1, len(latent) + 1),
                           'Eigenvalue': latent,
                           'ExplainedVariance_percent': explained})
 
preprocessed_df = pd.DataFrame(spectra_norm, columns=sample_names)
preprocessed_df.insert(0, 'Wavenumber', freq)
 
with pd.ExcelWriter('Resultados_PCA_Origin.xlsx', engine='openpyxl') as writer:
    scores_df.to_excel(writer, sheet_name='Scores', index=False)
    scores_std_df.to_excel(writer, sheet_name='Scores_Estandarizados', index=False)
    loadings_df.to_excel(writer, sheet_name='Loadings', index=False)
    summary_df.to_excel(writer, sheet_name='Summary', index=False)
    preprocessed_df.to_excel(writer, sheet_name='PreprocessedMatrix', index=False)
print("Archivo generado: Resultados_PCA_Origin.xlsx")
files.download('Resultados_PCA_Origin.xlsx')
 
#  PARTE 2 - PROYECCION DE LAS MUESTRAS BIOLOGICAS

# 2.1 Cargar folios biologicos (mismo eje de numero de onda que las referencias)
ruta_bio = "/content/Folios_seleccionados.xlsx"
bio = pd.read_excel(ruta_bio, index_col=0)
print(f"Biologicas: {bio.shape} | primer WN: {bio.index[0]} | ultimo: {bio.index[-1]}")
assert spectra_norm.shape[0] == bio.shape[0], \
    "El numero de puntos espectrales no coincide entre referencia y biologicas."
 
# 2.2 Preprocesamiento: normalizacion min-max por muestra (igual que las referencias)
X_bio = bio.to_numpy(dtype=float)
mins_bio = X_bio.min(axis=0)
maxs_bio = X_bio.max(axis=0)
ranges_bio = maxs_bio - mins_bio
ranges_bio[ranges_bio == 0] = np.finfo(float).eps
X_bio_norm = (X_bio - mins_bio) / ranges_bio
 
# 2.3 Centrado con la MEDIA DE REFERENCIA (no la de las biologicas)
media_ref = spectra_norm.mean(axis=1, keepdims=True)   # = pca.mean_
X_bio_centrado = X_bio_norm - media_ref
 
# 2.4 Proyeccion al espacio PCA: producto matricial por los loadings (PC1-PC4)
L = coeff[:, :4]
scores_bio = X_bio_centrado.T @ L                      # scores SIN estandarizar
 
# 2.5 Estandarizacion con la desviacion estandar DE REFERENCIA (mismo std_ref)
scores_bio_std = scores_bio / std_ref[:4]              # scores estandarizados
print("Biologicas proyectadas y estandarizadas:", scores_bio_std.shape)

#  PARTE 3 - CLASIFICACION POR DISTANCIA DE MAHALANOBIS
 
# 3.1 Centroides y covarianzas por clase, en el espacio ESTANDARIZADO
#     (el mismo espacio en el que quedaron las biologicas)
X_ref_4pc_std = scores[:, :4] / std_ref[:4]
groups_arr = np.array(groups)
 
centroides, covarianzas = {}, {}
for g in unique_groups:
    X_g = X_ref_4pc_std[groups_arr == g]
    centroides[g] = X_g.mean(axis=0)
    covarianzas[g] = np.cov(X_g.T) if X_g.shape[0] > 1 else None
 
# 3.2 Regularizacion de Tikhonov (analitica, por clase)
#     factor = 1e-3 si el grupo tiene < 6 muestras; 1e-4 en otro caso
covarianzas_reg = {}
for g in unique_groups:
    Sigma = covarianzas[g]
    n_g = (groups_arr == g).sum()
    factor = 1e-3 if n_g < 6 else 1e-4
    alpha = factor * np.mean(np.diag(Sigma))
    covarianzas_reg[g] = Sigma + alpha * np.eye(Sigma.shape[0])
 
covarianzas_inv = {g: np.linalg.inv(covarianzas_reg[g]) for g in unique_groups}
 
# 3.3 Distancia de Mahalanobis de cada folio a cada grupo -> grupo mas cercano
resultados = []
for i, folio in enumerate(bio.columns):
    x = scores_bio_std[i]
    dist = {g: mahalanobis(x, centroides[g], covarianzas_inv[g]) for g in unique_groups}
    g_min = min(dist, key=dist.get)
    resultados.append({'Folio': folio, 'Clasificacion': g_min,
                       'Distancia_min': dist[g_min],
                       **{f'D_{g}': dist[g] for g in unique_groups}})
df_resultados = pd.DataFrame(resultados)
print(df_resultados[['Folio', 'Clasificacion', 'Distancia_min']])
 
# 3.4 Variante con correccion bayesiana: score = D^2 + ln(det(Sigma))
#     Documentada en la metodologia (penaliza grupos muy dispersos). Menor score = mejor.
log_det = {g: np.log(np.linalg.det(covarianzas_reg[g])) for g in unique_groups}
resultados_bayes = []
for i, folio in enumerate(bio.columns):
    x = scores_bio_std[i]
    dist = {g: mahalanobis(x, centroides[g], covarianzas_inv[g]) for g in unique_groups}
    score_bayes = {g: dist[g] ** 2 + log_det[g] for g in unique_groups}
    g_min = min(score_bayes, key=score_bayes.get)
    resultados_bayes.append({'Folio': folio, 'Clasificacion': g_min,
                             'Distancia_min': round(dist[g_min], 4),
                             'Score_Bayes': round(score_bayes[g_min], 4)})
df_bayes = pd.DataFrame(resultados_bayes)
print(df_bayes)
 
# 3.5 Exportar distancias y scores de las biologicas
cols_D = [f'D_{g}' for g in unique_groups]
tabla = df_resultados.set_index('Folio')[cols_D].copy()
tabla.columns = unique_groups
tabla.insert(0, 'Clasificacion', df_resultados.set_index('Folio')['Clasificacion'])
tabla['D_min'] = df_resultados.set_index('Folio')['Distancia_min'].values
tabla['D2_min'] = tabla['D_min'] ** 2
 
scores_bio_std_df = pd.DataFrame(scores_bio_std, columns=[f'PC{k+1}' for k in range(4)])
scores_bio_std_df.insert(0, 'Folio', list(bio.columns))
scores_bio_raw_df = pd.DataFrame(scores_bio, columns=[f'PC{k+1}' for k in range(4)])
scores_bio_raw_df.insert(0, 'Folio', list(bio.columns))
 
with pd.ExcelWriter('distancias_mahalanobis_folios.xlsx', engine='openpyxl') as writer:
    tabla.round(3).to_excel(writer, sheet_name='Distancias')                 # espacio estandarizado
    scores_bio_std_df.round(4).to_excel(writer, sheet_name='Scores_bio_estand', index=False)
    scores_bio_raw_df.round(4).to_excel(writer, sheet_name='Scores_bio_sin_estand', index=False)
print("Archivo generado: distancias_mahalanobis_folios.xlsx")
files.download('distancias_mahalanobis_folios.xlsx')

#  PARTE 4 - COMPARACION CON DISTANCIA EUCLIDIANA

filas = []
for i, folio in enumerate(bio.columns):
    x = scores_bio_std[i]
    dist = {g: euclidiana(x, centroides[g]) for g in unique_groups}
    g_min = min(dist, key=dist.get)
    filas.append({'Folio': folio, 'Clasificacion_Euclid': g_min, 'Dist_min': dist[g_min],
                  **{f'E_{g}': dist[g] for g in unique_groups}})
df_euclid = pd.DataFrame(filas)
 
cols_e = ['Clasificacion_Euclid', 'Dist_min'] + [f'E_{g}' for g in unique_groups]
tabla_e = df_euclid.set_index('Folio')[cols_e]
tabla_e.round(4).to_excel('distancias_euclidianas_folios.xlsx')
print("Archivo generado: distancias_euclidianas_folios.xlsx")
files.download('distancias_euclidianas_folios.xlsx')

#  PARTE 5 - VISUALIZACIONES
 
# 5.1 Mapa de colores fijo por polimero
fixed_colors = {
    'ABS': '#e6194b', 'AC': '#4363d8', 'CO': '#3cb44b', 'PA': '#9400D3',
    'PC': '#f58231', 'PE': '#8B4513', 'PET': '#f032e6', 'PEVA': '#808000',
    'PLA': '#008080', 'PP': '#00bcd4', 'PS': '#56b4e9', 'PU': '#FFD700',
    'PVC': '#000075', 'R': '#C8A2C8',
}
extra_pool = iter(['#469990', '#ffe119', '#a9a9a9', '#aaffc3', '#dcbeff', '#42d4f4'])
color_map = {g: fixed_colors.get(g, next(extra_pool, '#cccccc')) for g in unique_groups}
 
 
# 5.2 Scree plot
n_highlight = min(4, len(explained))
plt.figure(figsize=(8, 5))
plt.plot(np.arange(1, len(explained) + 1), explained, '-o', linewidth=1.5)
plt.scatter(np.arange(1, n_highlight + 1), explained[:n_highlight], s=80)
plt.xlabel('Componente principal')
plt.ylabel('Varianza explicada (%)')
plt.title('Scree Plot')
plt.grid(True)
plt.show()
 
 
# 5.3 Score plots de referencia (PC1-PC2 y PC3-PC4)
plt.figure(figsize=(9, 7))
for g in unique_groups:
    idx = [i for i, grp in enumerate(groups) if grp == g]
    plt.scatter(scores_plot[idx, 0], scores_plot[idx, 1], s=60, label=g, color=color_map[g])
plt.xlabel('PC1 Score'); plt.ylabel('PC2 Score'); plt.title('Score Plot (PC1 vs PC2)')
plt.legend(title='Grupo', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.grid(True); plt.tight_layout(); plt.show()
 
if scores_plot.shape[1] >= 4:
    plt.figure(figsize=(9, 7))
    for g in unique_groups:
        idx = [i for i, grp in enumerate(groups) if grp == g]
        plt.scatter(scores_plot[idx, 2], scores_plot[idx, 3], s=60, label=g, color=color_map[g])
    plt.xlabel('PC3 Score'); plt.ylabel('PC4 Score'); plt.title('Score Plot (PC3 vs PC4)')
    plt.legend(title='Grupo', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.grid(True); plt.tight_layout(); plt.show()
 
 
# 5.4 Loadings (PC1-PC4 juntos y en subplots)
n_plot = min(4, coeff.shape[1])
plt.figure(figsize=(10, 6))
for k in range(n_plot):
    plt.plot(freq, coeff[:, k], linewidth=1.5, label=f'PC{k+1}')
plt.xlabel('Numero de onda (cm$^{-1}$)'); plt.ylabel('Loading'); plt.title('Loadings (PC1-PC4)')
plt.legend(); plt.grid(True); plt.show()
 
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
for k in range(n_plot):
    axes[k].plot(freq, coeff[:, k], linewidth=1.5)
    axes[k].set_xlabel('Numero de onda (cm$^{-1}$)'); axes[k].set_ylabel('Loading')
    axes[k].set_title(f'PC{k+1} Loading'); axes[k].grid(True)
for j in range(n_plot, 4):
    axes[j].axis('off')
plt.tight_layout(); plt.show()
 
 
# 5.5 Score plots con las biologicas superpuestas (estrellas negras)
etiqueta_bio = "MTejido"
plt.figure(figsize=(9, 7))
for g in unique_groups:
    idx = [i for i, grp in enumerate(groups) if grp == g]
    plt.scatter(scores_plot[idx, 0], scores_plot[idx, 1], s=60, label=g, color=color_map[g], alpha=0.7)
plt.scatter(scores_bio_std[:, 0], scores_bio_std[:, 1], marker='*', s=150,
            color='black', label=etiqueta_bio, zorder=5)
plt.xlabel(f'PC1 ({explained[0]:.1f}%)'); plt.ylabel(f'PC2 ({explained[1]:.1f}%)')
plt.title('Score Plot PC1 vs PC2 - con biologicas')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
plt.grid(True); plt.tight_layout(); plt.show()
 
plt.figure(figsize=(9, 7))
for g in unique_groups:
    idx = [i for i, grp in enumerate(groups) if grp == g]
    plt.scatter(scores_plot[idx, 2], scores_plot[idx, 3], s=60, label=g, color=color_map[g], alpha=0.7)
plt.scatter(scores_bio_std[:, 2], scores_bio_std[:, 3], marker='*', s=150,
            color='black', label=etiqueta_bio, zorder=5)
plt.xlabel(f'PC3 ({explained[2]:.1f}%)'); plt.ylabel(f'PC4 ({explained[3]:.1f}%)')
plt.title('Score Plot PC3 vs PC4 - con biologicas')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
plt.grid(True); plt.tight_layout(); plt.show()
 
 
# 5.6 3D interactivo: referencias (por grupo) + biologicas proyectadas
fig = go.Figure()
for g in unique_groups:
    mask = groups_arr == g
    pts = X_ref_4pc_std[mask]
    fig.add_trace(go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode='markers', name=g,
        marker=dict(size=4, opacity=0.6, color=color_map[g])))
fig.add_trace(go.Scatter3d(
    x=scores_bio_std[:, 0], y=scores_bio_std[:, 1], z=scores_bio_std[:, 2],
    mode='markers+text', name='Folios', text=list(bio.columns),
    textposition='top center', textfont=dict(size=9),
    marker=dict(size=6, color='black', symbol='diamond')))
fig.update_layout(
    title='PCA - folios proyectados sobre la biblioteca de referencia',
    scene=dict(xaxis_title=f'PC1 ({explained[0]:.1f}%)',
               yaxis_title=f'PC2 ({explained[1]:.1f}%)',
               zaxis_title=f'PC3 ({explained[2]:.1f}%)'),
    legend=dict(itemsizing='constant'), width=900, height=700)
fig.show()
 
 
# 5.7 Elipsoides de Mahalanobis (1 sigma y 95 %) + referencias + biologicas
radio_95 = np.sqrt(chi2.ppf(0.95, df=3))   # ~ 2.795
 
for radio, etiqueta in [(1.0, '1sigma'), (radio_95, '95%')]:
    fig = go.Figure()
    for g in unique_groups:
        Sigma_3x3 = covarianzas_reg[g][:3, :3]
        mu_3 = centroides[g][:3]
        Xe, Ye, Ze = elipsoide_3d(mu_3, Sigma_3x3, radio_mahal=radio)
        fig.add_trace(go.Surface(x=Xe, y=Ye, z=Ze, name=g, legendgroup=g, showlegend=True,
                                 opacity=0.15, colorscale=[[0, color_map[g]], [1, color_map[g]]],
                                 showscale=False, hoverinfo='name'))
        fig.add_trace(go.Scatter3d(x=[mu_3[0]], y=[mu_3[1]], z=[mu_3[2]], mode='markers',
                                   marker=dict(size=5, color=color_map[g]),
                                   name=g, legendgroup=g, showlegend=False, hovertext=f'Centroide {g}'))
    for g in unique_groups:
        idx = groups_arr == g
        fig.add_trace(go.Scatter3d(
            x=X_ref_4pc_std[idx, 0], y=X_ref_4pc_std[idx, 1], z=X_ref_4pc_std[idx, 2],
            mode='markers', marker=dict(size=3, color=color_map[g], opacity=0.6),
            name=g, legendgroup=g, showlegend=False))
    fig.add_trace(go.Scatter3d(
        x=scores_bio_std[:, 0], y=scores_bio_std[:, 1], z=scores_bio_std[:, 2],
        mode='markers', marker=dict(size=6, color='black', symbol='diamond', opacity=0.9),
        name='Biologicas', hovertext=list(bio.columns)))
    fig.update_layout(
        title=f'Mahalanobis - elipsoides {etiqueta} (covarianza, PC1-PC3)',
        scene=dict(xaxis_title=f'PC1 ({explained[0]:.1f}%)',
                   yaxis_title=f'PC2 ({explained[1]:.1f}%)',
                   zaxis_title=f'PC3 ({explained[2]:.1f}%)'),
        legend=dict(title='Grupo'), height=800)
    fig.show()
 
 
# 5.8 Esferas euclidianas (comparacion visual: radio = std promedio por grupo)
fig = go.Figure()
for g in unique_groups:
    Sigma_3x3 = covarianzas_reg[g][:3, :3]
    mu_3 = centroides[g][:3]
    radio = np.sqrt(np.mean(np.diag(Sigma_3x3)))
    Xe, Ye, Ze = esfera_3d(mu_3, radio)
    fig.add_trace(go.Surface(x=Xe, y=Ye, z=Ze, name=g, legendgroup=g, showlegend=True,
                             opacity=0.15, colorscale=[[0, color_map[g]], [1, color_map[g]]],
                             showscale=False, hoverinfo='name'))
    fig.add_trace(go.Scatter3d(x=[mu_3[0]], y=[mu_3[1]], z=[mu_3[2]], mode='markers',
                               marker=dict(size=5, color=color_map[g]),
                               name=g, legendgroup=g, showlegend=False, hovertext=f'Centroide {g}'))
for g in unique_groups:
    idx = groups_arr == g
    fig.add_trace(go.Scatter3d(
        x=X_ref_4pc_std[idx, 0], y=X_ref_4pc_std[idx, 1], z=X_ref_4pc_std[idx, 2],
        mode='markers', marker=dict(size=3, color=color_map[g], opacity=0.6),
        name=g, legendgroup=g, showlegend=False))
fig.add_trace(go.Scatter3d(
    x=scores_bio_std[:, 0], y=scores_bio_std[:, 1], z=scores_bio_std[:, 2],
    mode='markers', marker=dict(size=6, color='black', symbol='diamond', opacity=0.9),
    name='Biologicas', hovertext=list(bio.columns)))
fig.update_layout(
    title='Euclidiana - esferas (radio = std promedio, PC1-PC3)',
    scene=dict(xaxis_title=f'PC1 ({explained[0]:.1f}%)',
               yaxis_title=f'PC2 ({explained[1]:.1f}%)',
               zaxis_title=f'PC3 ({explained[2]:.1f}%)'),
    legend=dict(title='Grupo'), height=800)
fig.show()
