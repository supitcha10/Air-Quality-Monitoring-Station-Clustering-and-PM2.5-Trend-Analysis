"""
================================================================
CRISP-DM Pipeline: PM2.5 Air Quality Analysis (2021-2024)
Thailand Monitoring Stations
================================================================
Business Understanding:
  1. REGRESSION   → ทำนายค่า PM2.5 รายวันในอนาคต
  2. CLUSTERING   → จัดกลุ่มสถานีตรวจวัดตามพฤติกรรม PM2.5

Libraries: pandas, numpy, scikit-learn, matplotlib, seaborn
================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

COLORS = {
    'primary': '#2563EB',
    'danger':  '#DC2626',
    'warning': '#F59E0B',
    'success': '#10B981',
    'purple':  '#7C3AED',
    'bg':      '#F8FAFC',
    'text':    '#1E293B',
}

# ─────────────────────────────────────────────
# PHASE 1 & 2: BUSINESS + DATA UNDERSTANDING
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  CRISP-DM PHASE 1-2: BUSINESS & DATA UNDERSTANDING")
print("="*60)

files = {
    2021: '/mnt/user-data/uploads/pm2_52021.csv',
    2022: '/mnt/user-data/uploads/pm2_52022.csv',
    2023: '/mnt/user-data/uploads/pm2_52023.csv',
    2024: '/mnt/user-data/uploads/pm2_52024.csv',
}

raw_frames = {}
for year, path in files.items():
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
    df['Year'] = year
    raw_frames[year] = df
    print(f"  ✔ {year}: {df.shape[0]} rows, {df.shape[1]-2} stations, "
          f"{df.isnull().sum().sum()} nulls")

# ─────────────────────────────────────────────
# PHASE 3: DATA PREPARATION
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  CRISP-DM PHASE 3: DATA PREPARATION")
print("="*60)

# Align columns: use only stations present in ALL years
common_cols = None
for df in raw_frames.values():
    station_cols = [c for c in df.columns if c not in ['Date', 'Year']]
    common_cols = set(station_cols) if common_cols is None else common_cols & set(station_cols)

common_cols = sorted(list(common_cols))
print(f"  Common stations across all years: {len(common_cols)}")

frames_aligned = []
for year, df in raw_frames.items():
    keep = ['Date', 'Year'] + common_cols
    frames_aligned.append(df[keep])

combined = pd.concat(frames_aligned, ignore_index=True)
combined = combined.sort_values('Date').reset_index(drop=True)

# Convert station columns to numeric
for col in common_cols:
    combined[col] = pd.to_numeric(combined[col], errors='coerce')

# Compute national daily mean
combined['pm25_mean']   = combined[common_cols].mean(axis=1)
combined['pm25_max']    = combined[common_cols].max(axis=1)
combined['pm25_min']    = combined[common_cols].min(axis=1)
combined['pm25_std']    = combined[common_cols].std(axis=1)
combined['station_count'] = combined[common_cols].notna().sum(axis=1)

# Drop rows with no data at all
combined = combined.dropna(subset=['pm25_mean'])

# Impute missing stations (median per station)
imputer = SimpleImputer(strategy='median')
combined[common_cols] = imputer.fit_transform(combined[common_cols])

# Feature Engineering for Regression
combined['month']       = combined['Date'].dt.month
combined['dayofyear']   = combined['Date'].dt.dayofyear
combined['dayofweek']   = combined['Date'].dt.dayofweek
combined['quarter']     = combined['Date'].dt.quarter
combined['season']      = combined['month'].map(
    {12:'หนาว',1:'หนาว',2:'หนาว',
     3:'ร้อน',4:'ร้อน',5:'ร้อน',
     6:'ฝน',7:'ฝน',8:'ฝน',9:'ฝน',10:'ฝน',11:'ฝน'})

# Lag features (1, 3, 7 days)
combined = combined.sort_values('Date').reset_index(drop=True)
for lag in [1, 3, 7]:
    combined[f'lag_{lag}'] = combined['pm25_mean'].shift(lag)
combined['rolling_7d']  = combined['pm25_mean'].shift(1).rolling(7).mean()
combined['rolling_30d'] = combined['pm25_mean'].shift(1).rolling(30).mean()

combined = combined.dropna(subset=['lag_1','lag_3','lag_7','rolling_7d','rolling_30d'])

print(f"  Final dataset: {combined.shape[0]} rows, {combined.shape[1]} columns")
print(f"  Date range: {combined['Date'].min().date()} → {combined['Date'].max().date()}")
print(f"  PM2.5 mean stats:\n{combined['pm25_mean'].describe().round(2)}")

# PM2.5 hazard classification (WHO / Thai standard)
def classify_pm25(v):
    if v <= 12:   return 'ดี (0-12)'
    elif v <= 35: return 'ปานกลาง (13-35)'
    elif v <= 55: return 'เริ่มส่งผล (36-55)'
    elif v <= 150: return 'มีผลต่อสุขภาพ (56-150)'
    else:          return 'อันตราย (>150)'

combined['hazard_class'] = combined['pm25_mean'].apply(classify_pm25)

# ─────────────────────────────────────────────
# PHASE 4A: REGRESSION MODEL
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  CRISP-DM PHASE 4A: REGRESSION – ทำนาย PM2.5 รายวัน")
print("="*60)

reg_features = ['month','dayofyear','dayofweek','quarter',
                'lag_1','lag_3','lag_7','rolling_7d','rolling_30d',
                'pm25_std','station_count']

X = combined[reg_features].copy()
y = combined['pm25_mean']

# Impute any remaining NaNs in features
feat_imputer = SimpleImputer(strategy='median')
X = pd.DataFrame(feat_imputer.fit_transform(X), columns=reg_features)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False)  # time-series split

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression':  Ridge(alpha=10),
    'Random Forest':     RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
}

reg_results = {}
for name, model in models.items():
    if name in ['Linear Regression', 'Ridge Regression']:
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    reg_results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'preds': preds}
    print(f"  {name:<25} MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}")

best_name = max(reg_results, key=lambda k: reg_results[k]['R2'])
best_preds = reg_results[best_name]['preds']
print(f"\n  🏆 Best Model: {best_name} (R²={reg_results[best_name]['R2']:.4f})")

# Feature importance (Random Forest)
rf_model = models['Random Forest']
feat_imp = pd.Series(rf_model.feature_importances_, index=reg_features).sort_values(ascending=False)

# ─────────────────────────────────────────────
# PHASE 4B: CLUSTERING MODEL
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  CRISP-DM PHASE 4B: CLUSTERING – จัดกลุ่มสถานีตรวจวัด")
print("="*60)

station_df = pd.DataFrame(imputer.transform(
    pd.concat([df[common_cols] for df in raw_frames.values()])
), columns=common_cols)

station_stats = pd.DataFrame({
    'mean':  combined[common_cols].mean(),
    'std':   combined[common_cols].std(),
    'max':   combined[common_cols].max(),
    'p75':   combined[common_cols].quantile(0.75),
    'p25':   combined[common_cols].quantile(0.25),
})

sc2 = StandardScaler()
X_clust = sc2.fit_transform(station_stats)

# Elbow method
inertias = []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_clust)
    inertias.append(km.inertia_)

# Fit final model with k=4
best_k = 4
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
km_final.fit(X_clust)
station_stats['cluster'] = km_final.labels_

cluster_label = {0:'กลุ่ม A: คุณภาพดี', 1:'กลุ่ม B: ปานกลาง',
                 2:'กลุ่ม C: เริ่มสูง', 3:'กลุ่ม D: PM2.5 สูง'}
# Sort clusters by mean PM2.5
cluster_means = station_stats.groupby('cluster')['mean'].mean().sort_values()
label_map = {old: idx for idx, old in enumerate(cluster_means.index)}
station_stats['cluster_sorted'] = station_stats['cluster'].map(label_map)
station_stats['cluster_name']   = station_stats['cluster_sorted'].map(cluster_label)

print(f"  K-Means with k={best_k} clusters:")
for c, grp in station_stats.groupby('cluster_sorted'):
    print(f"    {cluster_label[c]}: {len(grp)} stations, "
          f"avg PM2.5={grp['mean'].mean():.1f} μg/m³")

# PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_clust)
station_stats['pca1'] = X_pca[:, 0]
station_stats['pca2'] = X_pca[:, 1]

# ─────────────────────────────────────────────
# PHASE 5: EVALUATION – CHARTS
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  CRISP-DM PHASE 5: EVALUATION & VISUALIZATION")
print("="*60)

fig = plt.figure(figsize=(22, 28), facecolor=COLORS['bg'])
gs  = gridspec.GridSpec(5, 3, figure=fig,
                        hspace=0.55, wspace=0.38,
                        top=0.93, bottom=0.04, left=0.07, right=0.97)

# ── Title Banner ──────────────────────────────
fig.text(0.5, 0.965, 'CRISP-DM: PM2.5 Air Quality Analysis (2021-2024)',
         ha='center', va='top', fontsize=18, fontweight='bold', color=COLORS['text'])
fig.text(0.5, 0.948, 'Thailand Monitoring Stations  |  Regression + Clustering',
         ha='center', va='top', fontsize=11, color='#64748B')

palette = [COLORS['primary'], COLORS['success'], COLORS['warning'], COLORS['danger']]

# ── 1. Annual PM2.5 Trend ─────────────────────
ax1 = fig.add_subplot(gs[0, :2])
for i, year in enumerate([2021,2022,2023,2024]):
    sub = combined[combined['Year'] == year]
    ax1.plot(sub['dayofyear'], sub['pm25_mean'],
             color=palette[i], alpha=0.8, linewidth=1.4, label=str(year))
ax1.axhline(35, color=COLORS['warning'], linestyle='--', linewidth=1, alpha=0.7, label='WHO threshold 35')
ax1.axhline(55, color=COLORS['danger'],  linestyle='--', linewidth=1, alpha=0.7, label='Hazardous 55')
ax1.set_title('ค่า PM2.5 เฉลี่ยรายวัน (ระดับประเทศ) แยกตามปี', fontweight='bold', fontsize=12)
ax1.set_xlabel('วันที่ในปี'); ax1.set_ylabel('PM2.5 (μg/m³)')
ax1.legend(fontsize=9, ncol=3); ax1.set_facecolor(COLORS['bg'])
ax1.grid(axis='y', alpha=0.3)

# ── 2. Monthly Heatmap ────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
pivot = combined.groupby(['Year','month'])['pm25_mean'].mean().unstack()
sns.heatmap(pivot, ax=ax2, cmap='YlOrRd', annot=True, fmt='.0f',
            linewidths=0.5, cbar_kws={'label':'μg/m³'}, annot_kws={'size':8})
ax2.set_title('Heatmap PM2.5 เฉลี่ย\n(ปี × เดือน)', fontweight='bold', fontsize=11)
ax2.set_xlabel('เดือน'); ax2.set_ylabel('ปี')

# ── 3. Regression Actual vs Predicted ─────────
ax3 = fig.add_subplot(gs[1, :2])
test_dates = combined.iloc[len(X_train):]['Date'].values
ax3.plot(test_dates, y_test.values,  color=COLORS['text'],    linewidth=1.2, alpha=0.8, label='Actual')
ax3.plot(test_dates, best_preds,     color=COLORS['primary'], linewidth=1.5, alpha=0.9, label=f'Predicted ({best_name})')
ax3.fill_between(test_dates,
                 y_test.values - 5, y_test.values + 5,
                 color=COLORS['text'], alpha=0.08, label='±5 μg/m³ band')
ax3.set_title(f'Regression: Actual vs Predicted PM2.5\n{best_name}  |  R²={reg_results[best_name]["R2"]:.4f}  MAE={reg_results[best_name]["MAE"]:.2f}',
              fontweight='bold', fontsize=11)
ax3.set_ylabel('PM2.5 (μg/m³)'); ax3.legend(fontsize=9)
ax3.set_facecolor(COLORS['bg']); ax3.grid(axis='y', alpha=0.3)

# ── 4. Model Comparison ───────────────────────
ax4 = fig.add_subplot(gs[1, 2])
model_names_short = ['Linear', 'Ridge', 'RF', 'GBM']
r2_scores = [reg_results[k]['R2'] for k in models.keys()]
bars = ax4.barh(model_names_short, r2_scores,
                color=[COLORS['primary'] if v == max(r2_scores) else '#94A3B8' for v in r2_scores],
                edgecolor='white', height=0.5)
ax4.bar_label(bars, fmt='%.4f', padding=3, fontsize=9)
ax4.set_title('Model Comparison (R²)', fontweight='bold', fontsize=11)
ax4.set_xlabel('R² Score'); ax4.set_xlim(0, 1.1)
ax4.set_facecolor(COLORS['bg']); ax4.grid(axis='x', alpha=0.3)

# ── 5. Feature Importance ─────────────────────
ax5 = fig.add_subplot(gs[2, :2])
feat_colors = [COLORS['primary'] if 'lag' in f or 'rolling' in f
               else COLORS['success'] if 'month' in f or 'day' in f
               else COLORS['warning'] for f in feat_imp.index]
ax5.barh(feat_imp.index[::-1], feat_imp.values[::-1],
         color=feat_colors[::-1], edgecolor='white')
ax5.set_title('Feature Importance (Random Forest)', fontweight='bold', fontsize=11)
ax5.set_xlabel('Importance'); ax5.set_facecolor(COLORS['bg'])
ax5.grid(axis='x', alpha=0.3)

# ── 6. Residual Distribution ──────────────────
ax6 = fig.add_subplot(gs[2, 2])
residuals = y_test.values - best_preds
ax6.hist(residuals, bins=30, color=COLORS['purple'], edgecolor='white', alpha=0.8)
ax6.axvline(0, color=COLORS['danger'], linestyle='--', linewidth=1.5)
ax6.set_title('Residual Distribution\n(Actual − Predicted)', fontweight='bold', fontsize=11)
ax6.set_xlabel('Residual (μg/m³)'); ax6.set_ylabel('Count')
ax6.set_facecolor(COLORS['bg']); ax6.grid(axis='y', alpha=0.3)

# ── 7. Clustering PCA ─────────────────────────
ax7 = fig.add_subplot(gs[3, :2])
clust_palette = [COLORS['success'], COLORS['primary'], COLORS['warning'], COLORS['danger']]
for c in sorted(station_stats['cluster_sorted'].unique()):
    mask = station_stats['cluster_sorted'] == c
    ax7.scatter(station_stats.loc[mask,'pca1'],
                station_stats.loc[mask,'pca2'],
                c=clust_palette[c], label=cluster_label[c],
                s=90, alpha=0.85, edgecolors='white', linewidth=0.5)
ax7.set_title('Clustering สถานีตรวจวัด PM2.5 (PCA 2D)',
              fontweight='bold', fontsize=11)
ax7.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax7.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax7.legend(fontsize=9, loc='upper right'); ax7.set_facecolor(COLORS['bg'])
ax7.grid(alpha=0.25)

# ── 8. Elbow Curve ────────────────────────────
ax8 = fig.add_subplot(gs[3, 2])
ax8.plot(list(K_range), inertias, 'o-', color=COLORS['primary'],
         linewidth=2, markersize=7)
ax8.axvline(best_k, color=COLORS['danger'], linestyle='--', linewidth=1.5,
            label=f'Optimal k={best_k}')
ax8.set_title('Elbow Method\n(เลือกจำนวน Cluster)', fontweight='bold', fontsize=11)
ax8.set_xlabel('k (จำนวน Cluster)'); ax8.set_ylabel('Inertia')
ax8.legend(fontsize=9); ax8.set_facecolor(COLORS['bg']); ax8.grid(alpha=0.3)

# ── 9. Cluster Box Plot ───────────────────────
ax9 = fig.add_subplot(gs[4, :2])
cluster_data = []
cluster_labels_plot = []
for c in sorted(station_stats['cluster_sorted'].unique()):
    stations_in_c = station_stats[station_stats['cluster_sorted'] == c].index.tolist()
    vals = combined[stations_in_c].values.flatten()
    vals = vals[~np.isnan(vals)]
    cluster_data.append(vals)
    cluster_labels_plot.append(cluster_label[c])

bp = ax9.boxplot(cluster_data, labels=cluster_labels_plot,
                 patch_artist=True, notch=False,
                 medianprops=dict(color='white', linewidth=2))
for patch, color in zip(bp['boxes'], clust_palette):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
ax9.axhline(35, color=COLORS['warning'], linestyle='--', linewidth=1, alpha=0.7)
ax9.axhline(55, color=COLORS['danger'],  linestyle='--', linewidth=1, alpha=0.7)
ax9.set_title('การกระจายค่า PM2.5 แต่ละ Cluster', fontweight='bold', fontsize=11)
ax9.set_ylabel('PM2.5 (μg/m³)'); ax9.set_facecolor(COLORS['bg'])
ax9.grid(axis='y', alpha=0.3)

# ── 10. Hazard Class Distribution ────────────
ax10 = fig.add_subplot(gs[4, 2])
haz_order = ['ดี (0-12)', 'ปานกลาง (13-35)', 'เริ่มส่งผล (36-55)',
             'มีผลต่อสุขภาพ (56-150)', 'อันตราย (>150)']
haz_colors = [COLORS['success'], COLORS['primary'], COLORS['warning'],
              COLORS['danger'], '#7F1D1D']
haz_counts = combined['hazard_class'].value_counts()
labels_present = [h for h in haz_order if h in haz_counts.index]
sizes = [haz_counts[h] for h in labels_present]
colors_present = [haz_colors[haz_order.index(h)] for h in labels_present]
wedges, texts, autotexts = ax10.pie(
    sizes, labels=None, colors=colors_present,
    autopct='%1.1f%%', startangle=90,
    wedgeprops=dict(edgecolor='white', linewidth=1.5))
for at in autotexts: at.set_fontsize(8)
ax10.legend(wedges, labels_present, loc='lower center',
            bbox_to_anchor=(0.5, -0.25), fontsize=7, ncol=1)
ax10.set_title('สัดส่วนระดับอันตราย PM2.5\n(ตามมาตรฐาน WHO)', fontweight='bold', fontsize=11)

plt.savefig('/mnt/user-data/outputs/pm25_crisp_dm_dashboard.png',
            dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
print("  ✔ Dashboard saved!")

# ─────────────────────────────────────────────
# PHASE 6: DEPLOYMENT SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  CRISP-DM PHASE 6: DEPLOYMENT SUMMARY")
print("="*60)
print(f"""
  📊 REGRESSION – ทำนายค่า PM2.5 รายวัน
  ─────────────────────────────────────────
  Best Model : {best_name}
  R² Score   : {reg_results[best_name]['R2']:.4f}
  MAE        : {reg_results[best_name]['MAE']:.2f} μg/m³
  RMSE       : {reg_results[best_name]['RMSE']:.2f} μg/m³
  Top Feature: {feat_imp.index[0]} (importance={feat_imp.iloc[0]:.4f})

  🗺️  CLUSTERING – จัดกลุ่มสถานีตรวจวัด
  ─────────────────────────────────────────
  Algorithm  : K-Means  (k={best_k})
  Stations   : {len(common_cols)} สถานี → 4 กลุ่ม
  PCA Var    : {sum(pca.explained_variance_ratio_[:2])*100:.1f}% explained
""")

cluster_summary = station_stats.groupby('cluster_name').agg(
    สถานี=('mean','count'),
    เฉลี่ย=('mean', lambda x: round(x.mean(),1)),
    สูงสุด=('max', lambda x: round(x.mean(),1))
).reset_index()
print(cluster_summary.to_string(index=False))
print("\n  ✅ CRISP-DM Pipeline Complete!")
