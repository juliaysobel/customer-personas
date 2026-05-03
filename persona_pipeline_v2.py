# ============================================================
# persona_pipeline_v2.py
# Core pipeline — imported by app_v2.py (Streamlit UI)
#
# Sync with: personas_v2_test.ipynb
# Last updated: from notebook after retail + cafe dataset testing
#
# Feature names are fixed regardless of dataset.
# What changes per dataset is which raw column feeds each computation.
# The interpretation layer stays domain-agnostic because of this.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.tree import DecisionTreeClassifier


# ─────────────────────────────────────────────────────────────
# FEATURE DESCRIPTIONS — rule-based plain English
# Initialized empty here; defaults added via update() after import.
# engineer_features() adds dynamic entries for extra numeric,
# categorical, and boolean columns.
# Keys must match feature column names exactly.
# -1 = below global mean (low), 1 = above global mean (high)
# ─────────────────────────────────────────────────────────────
FEATURE_DESCRIPTIONS = {}

def _init_default_descriptions():
    FEATURE_DESCRIPTIONS.update({
        # Core behavioral dimensions
        'Recency':        {-1: 'recently active',                  1: 'inactive / dormant'},
        'Frequency':      {-1: 'occasional',                       1: 'frequent'},
        'Monetary_Sum':   {-1: 'low total spend',                  1: 'high total spend'},
        'Monetary_Mean':  {-1: 'low average transaction',          1: 'high average transaction'},
        'Monetary_Max':   {-1: 'small individual transactions',    1: 'large individual transactions'},
        'Monetary_Std':   {-1: 'consistent spend',                 1: 'variable / unpredictable spend'},
        # Temporal patterns
        # Retail: weekend shopping | Ride-hailing: weekend rides | Subscription: weekend logins
        'Pct_Weekend':    {-1: 'weekday-leaning',                  1: 'weekend-leaning'},
        # Retail: morning shopping | Ride-hailing: AM commuter | Subscription: morning sessions
        'Pct_Morning':    {-1: 'afternoon or evening activity',    1: 'morning activity'},
        # Retail: spread across many days | Ride-hailing: daily vs. binge rider
        'Active_Days':    {-1: 'activity in few days',             1: 'activity spread across many days'},
    })

_init_default_descriptions()

DEVIATION_THRESHOLD = 0.5
PROTECTED_FEATURES  = {'Recency', 'Frequency', 'Monetary_Sum'}
MAX_K               = 5      # cap for interpretability
MIN_SIL_IMPROVEMENT = 0.02   # only increase k if silhouette improves by this much


# ─────────────────────────────────────────────
# STEP 1 · LOAD DATA
# ─────────────────────────────────────────────

def load_data(filepath_or_buffer, sheet_name=0):
    """
    Load CSV or Excel. Auto-detects format from filename extension.
    For Excel with multiple sheets, caller should detect sheets first
    and pass the chosen sheet_name.
    Returns (df, error_string). error_string is None on success.
    """
    try:
        name = getattr(filepath_or_buffer, 'name', str(filepath_or_buffer))
        if name.endswith('.csv'):
            df = pd.read_csv(filepath_or_buffer, encoding='latin-1')
        elif name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(filepath_or_buffer, sheet_name=sheet_name)
        else:
            df = pd.read_csv(filepath_or_buffer, encoding='latin-1')
        return df, None
    except Exception as e:
        return None, str(e)


def get_sheet_names(filepath_or_buffer):
    """
    For Excel files, return list of sheet names.
    Returns empty list for CSV or on error.
    """
    try:
        name = getattr(filepath_or_buffer, 'name', str(filepath_or_buffer))
        if name.endswith(('.xlsx', '.xls')):
            xl = pd.ExcelFile(filepath_or_buffer)
            return xl.sheet_names
        return []
    except:
        return []


# ─────────────────────────────────────────────
# STEP 2 · DETECT SCHEMA
# ─────────────────────────────────────────────

def detect_schema(df):
    """
    Classify each column by role and suggest required mappings.

    dtype logic:
    - int64/float64 → always 'numeric' (regardless of unique count)
      exception: binary columns (nunique <= 2) → 'boolean'
    - datetime dtype → 'datetime'
    - object that parses as datetime → 'datetime'
    - object otherwise → 'categorical'
    - bool → 'boolean'

    Returns (roles_dict, suggestions_dict).
    """
    roles = {}
    for col in df.columns:
        dtype = df[col].dtype
        if dtype == object:
            try:
                pd.to_datetime(df[col].dropna().head(50))
                roles[col] = 'datetime'
                continue
            except:
                pass
        if dtype in ['datetime64[ns]', 'datetime64[ns, UTC]']:
            roles[col] = 'datetime'
        elif dtype in ['int64', 'float64']:
            # Always numeric — only boolean if genuinely binary
            n = df[col].nunique()
            roles[col] = 'boolean' if n <= 2 else 'numeric'
        elif dtype == object:
            roles[col] = 'categorical'
        elif dtype == bool:
            roles[col] = 'boolean'
        else:
            roles[col] = 'unknown'

    suggestions = {
        'customer_id': None, 'datetime': None,
        'value': None, 'transaction_id': None
    }
    id_kw   = ['customer', 'client', 'user', 'member', 'account']
    date_kw = ['date', 'time', 'invoice', 'order', 'created', 'timestamp']
    val_kw  = ['price', 'amount', 'spend', 'revenue', 'total', 'fare',
               'cost', 'sales', 'monetary', 'value', 'payment']
    txn_kw  = ['invoice', 'order', 'transaction', 'receipt', 'txn']

    for col in df.columns:
        cl = col.lower().replace(' ', '_').replace('-', '_')
        if not suggestions['customer_id'] and any(k in cl for k in id_kw):
            suggestions['customer_id'] = col
        if not suggestions['datetime'] and (
                roles[col] == 'datetime' or any(k in cl for k in date_kw)):
            suggestions['datetime'] = col
        if not suggestions['value'] and roles[col] == 'numeric' and any(k in cl for k in val_kw):
            suggestions['value'] = col
        if not suggestions['transaction_id'] and any(k in cl for k in txn_kw) \
                and col != suggestions['customer_id']:
            suggestions['transaction_id'] = col

    return roles, suggestions


# ─────────────────────────────────────────────
# EXPLORATORY COLUMN ANALYSIS
# ─────────────────────────────────────────────

def exploratory_analysis(df):
    """
    Scan numeric columns for variance and correlation.
    Returns (variance_series, correlated_pairs_list).
    Surfaces candidate features — high variance at transaction level
    does not guarantee new signal after aggregation.
    """
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if not numeric_cols:
        return pd.Series(dtype=float), []

    variance_ranked = df[numeric_cols].var().sort_values(ascending=False)

    corr = df[numeric_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = [
        (c1, c2, round(upper.loc[c1, c2], 2))
        for c1 in upper.columns
        for c2 in upper.columns
        if pd.notna(upper.loc[c1, c2]) and upper.loc[c1, c2] > 0.7
    ]
    pairs_sorted = sorted(pairs, key=lambda x: x[2], reverse=True)

    return variance_ranked, pairs_sorted[:8]


# ─────────────────────────────────────────────
# STEP 3 · ENGINEER FEATURES
# ─────────────────────────────────────────────

def engineer_features(df, mappings, categorical_cols=None,
                      boolean_cols=None, extra_numeric_cols=None):
    """
    Compute a rich behavioral feature set per customer.
    Feature names are fixed; raw column names come from mappings.

    DEFAULT FEATURES (always computed):
      Recency      — days since last transaction
                     [retail: last purchase | ridehail: last ride | sub: last login]
      Frequency    — count of unique transactions
                     [retail: orders | ridehail: rides | sub: sessions/renewals]
      Monetary_Sum — total value across all transactions
      Monetary_Mean — average transaction value
      Monetary_Max  — largest single transaction
                     [retail: biggest order | ridehail: priciest ride]
      Monetary_Std  — variability in transaction values
      Pct_Weekend  — share of transactions on weekends
                     [retail: weekend shopper | ridehail: weekend rider]
      Pct_Morning  — share of transactions before noon
                     [retail: morning shopper | ridehail: AM commuter]
      Active_Days  — distinct calendar days with any transaction

    OPTIONAL FEATURES (if columns provided):
      extra_numeric_cols → {col}_Sum/Mean/Max/Std per customer
                           [e.g. Quantity → bulk vs. single-item buyers]
      categorical_cols   → {col}_Diversity = nunique/count per customer
                           [e.g. product variety, route variety]
      boolean_cols       → {col}_Rate = mean (proportion flagged)
                           [e.g. promo rate, surge acceptance rate]
    """
    df = df.copy()
    cid   = mappings['customer_id']
    dtime = mappings['datetime']
    val   = mappings['value']
    txn   = mappings.get('transaction_id')

    df[dtime] = pd.to_datetime(df[dtime], errors='coerce')
    df = df.dropna(subset=[cid, dtime, val])
    df = df[df[val] > 0]
    df = df[df[val] <= df[val].quantile(0.99)]

    snapshot = df[dtime].max() + pd.Timedelta(days=1)

    agg = {
        # Days since most recent transaction
        'Recency':       (dtime, lambda x: (snapshot - x.max()).days),
        # Total value across all transactions
        'Monetary_Sum':  (val, 'sum'),
        # Average transaction value
        'Monetary_Mean': (val, 'mean'),
        # Largest single transaction
        'Monetary_Max':  (val, 'max'),
        # Variability in transaction values
        'Monetary_Std':  (val, lambda x: x.std() if len(x) > 1 else 0),
    }
    # Count of unique transactions
    agg['Frequency'] = (txn, 'nunique') if txn else (val, 'count')

    features = df.groupby(cid).agg(**agg).reset_index()

    # Temporal features
    temporal = df.groupby(cid).apply(lambda g: pd.Series({
        'Pct_Weekend': (g[dtime].dt.dayofweek >= 5).mean(),
        'Pct_Morning': (g[dtime].dt.hour < 12).mean(),
        'Active_Days': g[dtime].dt.date.nunique(),
    })).reset_index()
    features = features.merge(temporal, on=cid, how='left')

    # Extra numeric columns
    if extra_numeric_cols:
        for col in extra_numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df_col = df[df[col] > 0].copy()
                extra_agg = df_col.groupby(cid).agg(**{
                    f'{col}_Sum':  (col, 'sum'),
                    f'{col}_Mean': (col, 'mean'),
                    f'{col}_Max':  (col, 'max'),
                    f'{col}_Std':  (col, lambda x: x.std() if len(x) > 1 else 0),
                }).reset_index()
                features = features.merge(extra_agg, on=cid, how='left')
                for suffix, low_phrase, high_phrase in [
                    ('_Sum',  f'low total {col.lower()}',       f'high total {col.lower()}'),
                    ('_Mean', f'low average {col.lower()}',     f'high average {col.lower()}'),
                    ('_Max',  f'small {col.lower()} per order', f'large {col.lower()} per order'),
                    ('_Std',  f'consistent {col.lower()}',      f'variable {col.lower()}'),
                ]:
                    feat_name = f'{col}{suffix}'
                    if feat_name not in FEATURE_DESCRIPTIONS:
                        FEATURE_DESCRIPTIONS[feat_name] = {
                            -1: low_phrase, 1: high_phrase
                        }

    # Categorical diversity features
    if categorical_cols:
        for col in categorical_cols:
            if col in df.columns:
                div = df.groupby(cid).apply(
                    lambda g: g[col].nunique() / len(g)
                ).reset_index(name=f'{col}_Diversity')
                features = features.merge(div, on=cid, how='left')
                if f'{col}_Diversity' not in FEATURE_DESCRIPTIONS:
                    FEATURE_DESCRIPTIONS[f'{col}_Diversity'] = {
                        -1: f'low {col.lower()} variety',
                        1:  f'high {col.lower()} variety'
                    }

    # Boolean/flag rate features
    if boolean_cols:
        for col in boolean_cols:
            if col in df.columns:
                rate = df.groupby(cid)[col].mean().reset_index()
                rate.columns = [cid, f'{col}_Rate']
                features = features.merge(rate, on=cid, how='left')
                if f'{col}_Rate' not in FEATURE_DESCRIPTIONS:
                    FEATURE_DESCRIPTIONS[f'{col}_Rate'] = {
                        -1: f'rarely {col.lower()}',
                        1:  f'frequently {col.lower()}'
                    }

    return features.fillna(0)


# ─────────────────────────────────────────────
# STEP 4 · REDUCE FEATURES
# ─────────────────────────────────────────────

def reduce_features(features_df, customer_id_col,
                    variance_threshold=0.01, correlation_threshold=0.92):
    """
    Drop low-variance and highly correlated features.
    PROTECTED_FEATURES are never dropped regardless of correlation.
    Returns (X_scaled_df, dropped_cols, scaler, feature_cols).
    """
    numeric_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
    if customer_id_col in numeric_cols:
        numeric_cols.remove(customer_id_col)

    X = features_df[numeric_cols].copy()

    variances = X.var()
    low_var = [c for c in variances[variances < variance_threshold].index
               if c not in PROTECTED_FEATURES]
    X = X.drop(columns=low_var)

    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_corr = [c for c in upper.columns
                 if any(upper[c] > correlation_threshold)
                 and c not in PROTECTED_FEATURES]
    X = X.drop(columns=high_corr)

    dropped    = low_var + high_corr
    feature_cols = X.columns.tolist()

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_cols, index=features_df.index)

    return X_scaled_df, dropped, scaler, feature_cols


# ─────────────────────────────────────────────
# STEP 5 · AUTO-SELECT K + CLUSTER
# ─────────────────────────────────────────────

def auto_select_k(X_scaled_df, k_min=2, k_max=8):
    """
    Evaluate k values. No random_state — intentional.
    Uses n_init=10 (KMeans picks best of 10 random inits internally).

    Auto-selection logic:
    - Start at k=3 (skip k=2 — too coarse)
    - Only increase k if silhouette improves by >= MIN_SIL_IMPROVEMENT
    - Hard cap at MAX_K for interpretability

    Returns (best_k, k_range, inertias, sil_scores).
    """
    k_range = list(range(k_min, k_max + 1))
    inertias, sil_scores = [], []

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10)
        labels = km.fit_predict(X_scaled_df)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled_df, labels))

    # Auto-select
    best_k   = k_range[1]   # start at k=3
    best_sil = sil_scores[1]
    for k, s in zip(k_range[2:], sil_scores[2:]):
        if k > MAX_K:
            break
        if s - best_sil >= MIN_SIL_IMPROVEMENT:
            best_k   = k
            best_sil = s

    return best_k, k_range, inertias, sil_scores


def cluster(X_scaled_df, k):
    """
    Fit KMeans with chosen k. No random_state — intentional.
    Runs stability check (10 independent runs).
    Returns (labels, sil_score, mean_sil, std_sil).
    """
    km     = KMeans(n_clusters=k, n_init=10)
    labels = km.fit_predict(X_scaled_df)
    sil    = silhouette_score(X_scaled_df, labels)

    stab = [
        silhouette_score(X_scaled_df,
                         KMeans(n_clusters=k, n_init=10).fit_predict(X_scaled_df))
        for _ in range(10)
    ]
    return labels, sil, round(np.mean(stab), 3), round(np.std(stab), 4)


# ─────────────────────────────────────────────
# STEP 6 · DEVIATION PROFILES + DESCRIPTIONS
# ─────────────────────────────────────────────

def cluster_deviation_profiles(features_df, labels, feature_cols, customer_id_col):
    """
    For each cluster, compute std deviation from global mean per feature.
    Positive = above average, negative = below average.
    Returns (deviation_df, profile_df).
    """
    df = features_df[feature_cols].copy()
    df['Cluster'] = labels

    global_mean = df[feature_cols].mean()
    global_std  = df[feature_cols].std().replace(0, 1)

    profile   = df.groupby('Cluster')[feature_cols].mean()
    deviation = (profile - global_mean) / global_std

    size = pd.Series(labels).value_counts().sort_index()
    profile['Size']     = size
    profile['Size_Pct'] = (size / len(labels) * 100).round(1)

    return deviation.round(3), profile.round(2)


def generate_description(deviation_row, top_n=4):
    """
    Generate plain English description for one cluster.
    Uses FEATURE_DESCRIPTIONS rules.
    Features near 0 (within DEVIATION_THRESHOLD) are skipped —
    they don't distinguish this cluster.
    """
    phrases = []
    ranked  = deviation_row.abs().sort_values(ascending=False)

    for feat in ranked.index[:top_n]:
        if feat not in FEATURE_DESCRIPTIONS:
            continue
        dev = deviation_row[feat]
        if dev > DEVIATION_THRESHOLD:
            phrases.append(FEATURE_DESCRIPTIONS[feat][1])
        elif dev < -DEVIATION_THRESHOLD:
            phrases.append(FEATURE_DESCRIPTIONS[feat][-1])

    return ' · '.join(phrases) if phrases else 'similar to global average'


def describe_all_clusters(deviation_df):
    """Generate descriptions for all clusters. Returns {cluster_id: str}."""
    return {
        cid: generate_description(deviation_df.loc[cid])
        for cid in deviation_df.index
    }


def top_differentiator(X_scaled_df, labels, feature_cols, cluster_id):
    """One-vs-rest decision tree, returns top feature name for one cluster."""
    binary = (labels == cluster_id).astype(int)
    dt = DecisionTreeClassifier(max_depth=4)
    dt.fit(X_scaled_df, binary)
    return feature_cols[dt.feature_importances_.argmax()]


def per_cluster_importances(X_scaled_df, labels, feature_cols, top_n=3):
    """
    One-vs-rest decision tree per cluster.
    Returns dict: {cluster_id: DataFrame with Feature + Importance columns}
    """
    result = {}
    for cid in sorted(set(labels)):
        binary = (labels == cid).astype(int)
        dt = DecisionTreeClassifier(max_depth=4)
        dt.fit(X_scaled_df, binary)
        imp = pd.DataFrame({
            'Feature':    feature_cols,
            'Importance': dt.feature_importances_
        }).sort_values('Importance', ascending=False)
        result[cid] = imp[imp['Importance'] > 0].head(top_n).reset_index(drop=True)
    return result


def global_feature_importance(X_scaled_df, labels, feature_cols):
    """Global decision tree on cluster labels. Returns sorted importances DataFrame."""
    dt = DecisionTreeClassifier(max_depth=5)
    dt.fit(X_scaled_df, labels)
    return pd.DataFrame({
        'Feature':    feature_cols,
        'Importance': dt.feature_importances_
    }).sort_values('Importance', ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────

def plot_elbow_silhouette(k_range, inertias, sil_scores, best_k):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(k_range, inertias, marker='o')
    ax1.set_title('Elbow Method — Inertia vs k')
    ax1.set_xlabel('k'); ax1.set_ylabel('Inertia')
    ax2.plot(k_range, sil_scores, marker='o', color='green')
    ax2.axvline(x=best_k, color='red', linestyle='--', alpha=0.7,
                label=f'Auto-selected k={best_k}')
    ax2.set_title('Silhouette Score vs k')
    ax2.set_xlabel('k'); ax2.set_ylabel('Silhouette Score')
    ax2.legend()
    plt.tight_layout()
    return fig


def plot_cluster_sizes(labels):
    counts = pd.Series(labels).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.bar(counts.index.astype(str), counts.values, color='steelblue')
    ax.bar_label(bars,
                 labels=[f'{v:,}\n({v/len(labels)*100:.1f}%)' for v in counts.values],
                 padding=3)
    ax.set_title('Customers per Cluster')
    ax.set_xlabel('Cluster'); ax.set_ylabel('Count')
    plt.tight_layout()
    return fig


def plot_deviation_heatmap(deviation_df, feature_cols):
    fig, ax = plt.subplots(figsize=(max(10, len(feature_cols) * 1.2), 4))
    sns.heatmap(deviation_df[feature_cols], annot=True, fmt='.2f',
                cmap='RdBu_r', center=0, ax=ax, linewidths=0.5,
                cbar_kws={'label': 'Std deviations from global mean'})
    ax.set_title('Per-Cluster Feature Deviations\n(red = above average, blue = below average)')
    plt.tight_layout()
    return fig


def plot_pairplot(features_df, labels, feature_cols, max_features=5):
    top_cols = feature_cols[:max_features]
    plot_df  = features_df[top_cols].copy()
    plot_df['Cluster'] = labels.astype(str)
    if len(plot_df) > 1000:
        plot_df = plot_df.sample(1000)
    # Sort so smallest clusters plot last (on top) for visibility
    size_map = plot_df['Cluster'].value_counts().to_dict()
    plot_df  = plot_df.sort_values('Cluster', key=lambda x: x.map(size_map), ascending=False)
    g = sns.pairplot(plot_df, hue='Cluster', diag_kind='kde',
                     plot_kws={'alpha': 0.5, 's': 20}, palette='tab10')
    g.fig.suptitle('Customer Distribution by Cluster (top 5 features)', y=1.01)
    return g.fig


def plot_global_importance(importances_df, top_n=10):
    top = importances_df.head(top_n)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top['Feature'][::-1], top['Importance'][::-1], color='steelblue')
    ax.set_title('Feature Importance — what separates clusters overall\n'
                 '(decision tree trained on cluster labels)')
    ax.set_xlabel('Importance')
    plt.tight_layout()
    return fig


def plot_per_cluster_importance(per_cluster_imp, feature_cols, best_k):
    fig, axes = plt.subplots(1, best_k, figsize=(4 * best_k, 4))
    if best_k == 1:
        axes = [axes]
    for i, cluster_id in enumerate(sorted(per_cluster_imp.keys())):
        imp = per_cluster_imp[cluster_id]
        axes[i].barh(imp['Feature'][::-1], imp['Importance'][::-1], color='steelblue')
        axes[i].set_title(f'Cluster {cluster_id}')
        axes[i].set_xlabel('Importance')
    plt.suptitle('Top Features per Cluster (one-vs-rest)', y=1.02)
    plt.tight_layout()
    return fig

