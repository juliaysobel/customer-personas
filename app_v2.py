# ============================================================
# app_v2.py — Streamlit UI (uses persona_pipeline_v2.py)
# Run: streamlit run app_v2.py
# Deploy: push app_v2.py + persona_pipeline_v2.py + requirements.txt to GitHub
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from persona_pipeline_v2 import (
    load_data, get_sheet_names, detect_schema, exploratory_analysis,
    engineer_features, reduce_features, auto_select_k, cluster,
    cluster_deviation_profiles, describe_all_clusters,
    top_differentiator, per_cluster_importances, global_feature_importance,
    plot_elbow_silhouette, plot_cluster_sizes, plot_deviation_heatmap,
    plot_pairplot, plot_global_importance, plot_per_cluster_importance
)

st.set_page_config(page_title="Persona Clustering", page_icon="🧩", layout="wide")

st.title("🧩 Customer Persona Clustering")
st.caption(
    "Upload any customer transaction dataset. "
    "The tool engineers behavioral features, clusters customers automatically, "
    "and describes what makes each group distinct."
)

# ── Session state ─────────────────────────────
for k in ['df', 'roles', 'suggestions',
          'mappings', 'cid_col', 'selected_extra', 'selected_cat', 'selected_bool',
          'features_df',
          'X_scaled', 'feature_cols', 'dropped_cols',
          'labels', 'sil_score', 'sil_std', 'best_k', 'k_range', 'inertias', 'sil_scores',
          'deviation_df', 'profile_df', 'descriptions', 'importances', 'per_cluster_imp',
          'step', 'loaded_file_key', 'pipeline_ready']:
    if k not in st.session_state:
        st.session_state[k] = None
if st.session_state['step'] is None:
    st.session_state['step'] = 1


# ════════════════════════════════════════════════
# STEP 1 — UPLOAD
# ════════════════════════════════════════════════
st.header("Step 1 — Upload your data")
st.write("Upload a CSV or Excel file. Each row should be one transaction.")

uploaded = st.file_uploader("Upload file", type=['csv', 'xlsx', 'xls'])

if uploaded is not None:
    file_key = f"{uploaded.name}_{uploaded.size}"

    if st.session_state['loaded_file_key'] != file_key:
        # New file — reset all pipeline state
        for k in ['df', 'roles', 'suggestions',
                  'mappings', 'cid_col', 'selected_extra', 'selected_cat', 'selected_bool',
                  'features_df', 'X_scaled', 'feature_cols', 'dropped_cols',
                  'labels', 'sil_score', 'sil_std', 'best_k', 'k_range', 'inertias', 'sil_scores',
                  'deviation_df', 'profile_df', 'descriptions', 'importances', 'per_cluster_imp',
                  'pipeline_ready']:
            st.session_state[k] = None
        st.session_state['step'] = 1

        sheet_name = 0
        if uploaded.name.endswith(('.xlsx', '.xls')):
            sheet_names = get_sheet_names(uploaded)
            uploaded.seek(0)
            if len(sheet_names) > 1:
                sheet_name = st.selectbox(
                    "Multiple sheets detected — choose one:", sheet_names)
                if not st.button("Load sheet", type="primary"):
                    st.info("Select a sheet above and click Load sheet to continue.")
                    st.stop()
            elif len(sheet_names) == 1:
                st.caption(f"Single sheet: {sheet_names[0]}")

        with st.status("Step 1 — Loading data...", expanded=True) as status:
            st.write("Reading file...")
            df, err = load_data(uploaded, sheet_name=sheet_name)
            if err:
                st.error(f"Could not load file: {err}"); st.stop()
            st.write(f"✓ {len(df):,} rows × {len(df.columns)} columns")
            roles, suggestions = detect_schema(df)
            st.write("✓ Schema detected")
            status.update(label="Step 1 — Data loaded ✅", state="complete", expanded=False)

        st.session_state.update({
            'df': df, 'roles': roles, 'suggestions': suggestions,
            'loaded_file_key': file_key, 'step': 2
        })
        st.dataframe(df.head(5), use_container_width=True)


# ════════════════════════════════════════════════
# STEP 2 — COLUMN MAPPINGS
# ════════════════════════════════════════════════
if st.session_state['step'] >= 2 and st.session_state['df'] is not None:
    df          = st.session_state['df']
    suggestions = st.session_state['suggestions']
    roles       = st.session_state['roles']

    st.divider()
    st.header("Step 2 — Confirm column mappings")

    if st.session_state['step'] == 2:
        variance_ranked, corr_pairs = exploratory_analysis(df)
        with st.expander("🔍 Exploratory column analysis", expanded=False):
            st.caption(
                "High variance at transaction level does not guarantee new signal after "
                "aggregation — use as a guide, verify after feature engineering."
            )
            st.write("**High variance columns (most signal):**")
            st.dataframe(variance_ranked.head(8).rename("Variance").reset_index()
                         .rename(columns={'index': 'Column'}), use_container_width=True)
            if corr_pairs:
                st.write("**Highly correlated pairs (r > 0.7 — may be redundant):**")
                st.dataframe(pd.DataFrame(corr_pairs, columns=['Column A', 'Column B', 'r']),
                             use_container_width=True)
            else:
                st.write("No highly correlated pairs found.")

        st.write("The tool has guessed which columns to use. Confirm or correct before continuing.")

        opts = ['(none)'] + df.columns.tolist()
        def pick(label, suggested, help_text):
            idx = opts.index(suggested) if suggested in opts else 0
            return st.selectbox(label, opts, index=idx, help=help_text)

        c1, c2 = st.columns(2)
        with c1:
            cid_col  = pick("Customer ID *",       suggestions.get('customer_id')    or '(none)', "Unique customer identifier")
            date_col = pick("Transaction date *",  suggestions.get('datetime')       or '(none)', "Date/datetime of each transaction")
        with c2:
            val_col  = pick("Transaction value *", suggestions.get('value')          or '(none)', "Spend, fare, amount, etc.")
            txn_col  = pick("Transaction ID",      suggestions.get('transaction_id') or '(none)', "Invoice/order ID (optional)")

        already_mapped = [cid_col, date_col, val_col, txn_col]

        st.write("**Optional enrichment**")
        numeric_opts = [c for c in df.select_dtypes(include=np.number).columns
                        if c not in already_mapped]
        cat_opts     = [c for c, r in roles.items()
                        if r == 'categorical' and c not in already_mapped]
        bool_opts    = [c for c, r in roles.items()
                        if r in ['boolean', 'categorical'] and c not in already_mapped]

        selected_extra = st.multiselect(
            "Extra numeric columns → Sum, Mean, Max, Std per customer "
            "(e.g. Quantity — check exploratory analysis first)",
            numeric_opts
        )
        selected_cat  = st.multiselect(
            "Categorical columns → diversity scores (product type, country...)", cat_opts)
        selected_bool = st.multiselect(
            "Flag columns → usage rates (promo, cancelled...)", bool_opts)

        if any(c == '(none)' for c in [cid_col, date_col, val_col]):
            st.warning("Map the three required columns (*) to continue.")

        elif st.button("▶ Confirm mappings", type="primary"):
            mappings = {
                'customer_id':    cid_col,
                'datetime':       date_col,
                'value':          val_col,
                'transaction_id': txn_col if txn_col != '(none)' else None
            }
            st.session_state.update({
                'mappings':       mappings,
                'cid_col':        cid_col,
                'selected_extra': selected_extra,
                'selected_cat':   selected_cat,
                'selected_bool':  selected_bool,
                'step':           3,
                'pipeline_ready': False
            })
            st.rerun()

    else:
        m = st.session_state.get('mappings', {})
        st.caption(
            f"**Mappings confirmed** — "
            f"Customer ID: `{m.get('customer_id')}` | "
            f"Date: `{m.get('datetime')}` | "
            f"Value: `{m.get('value')}` | "
            f"Transaction ID: `{m.get('transaction_id') or 'none'}`"
        )


# ════════════════════════════════════════════════
# STEP 3 — FEATURE ENGINEERING
# ════════════════════════════════════════════════
if st.session_state['step'] >= 3 and st.session_state.get('mappings'):
    st.divider()
    st.header("Step 3 — Feature Engineering")

    if st.session_state['features_df'] is None:
        # Intermediate rerun: let the clean frame (no form) render before computation starts
        if st.session_state.get('pipeline_ready') is False:
            st.session_state['pipeline_ready'] = True
            st.rerun()

        df             = st.session_state['df']
        mappings       = st.session_state['mappings']
        cid_col        = st.session_state['cid_col']
        selected_extra = st.session_state.get('selected_extra') or []
        selected_cat   = st.session_state.get('selected_cat')   or []
        selected_bool  = st.session_state.get('selected_bool')  or []

        with st.status("Engineering features...", expanded=True) as status:
            features_df = engineer_features(
                df, mappings,
                categorical_cols=selected_cat   or None,
                boolean_cols=selected_bool      or None,
                extra_numeric_cols=selected_extra or None
            )
            feat_list  = [c for c in features_df.columns if c != cid_col]
            feat_count = len(feat_list)
            st.write(f"✓ {len(features_df):,} customers × {feat_count} features")
            status.update(label="Step 3 — Features ready ✅", state="complete", expanded=False)

        st.session_state.update({'features_df': features_df, 'step': 4})
        st.rerun()

    else:
        features_df = st.session_state['features_df']
        cid_col     = st.session_state['cid_col']
        feat_list   = [c for c in features_df.columns if c != cid_col]
        st.caption(f"{len(features_df):,} customers · {len(feat_list)} features engineered")
        with st.expander("Feature details", expanded=False):
            st.write(f"**Features:** {feat_list}")
            st.dataframe(features_df[feat_list].describe().round(2), use_container_width=True)


# ════════════════════════════════════════════════
# STEP 4 — FEATURE REDUCTION
# ════════════════════════════════════════════════
if st.session_state['step'] >= 4 and st.session_state['features_df'] is not None:
    st.divider()
    st.header("Step 4 — Feature Reduction")

    if st.session_state['X_scaled'] is None:
        features_df = st.session_state['features_df']
        cid_col     = st.session_state['cid_col']

        with st.status("Reducing features...", expanded=True) as status:
            X_scaled, dropped_cols, scaler, feature_cols = reduce_features(features_df, cid_col)
            st.write(f"✓ {len(feature_cols)} features kept")
            if dropped_cols:
                st.write(f"✓ Dropped {len(dropped_cols)}: {dropped_cols}")
            status.update(label="Step 4 — Features reduced ✅", state="complete", expanded=False)

        st.session_state.update({
            'X_scaled': X_scaled, 'feature_cols': feature_cols,
            'dropped_cols': dropped_cols, 'step': 5
        })
        st.rerun()

    else:
        feature_cols = st.session_state['feature_cols']
        dropped_cols = st.session_state['dropped_cols'] or []
        st.caption(f"{len(feature_cols)} features kept · {len(dropped_cols)} dropped")
        with st.expander("Reduction details", expanded=False):
            st.write(f"**Kept:** {feature_cols}")
            if dropped_cols:
                st.write(f"**Dropped** (low variance or high correlation): {dropped_cols}")
            st.caption("Recency, Frequency, and Monetary_Sum are always kept.")


# ════════════════════════════════════════════════
# STEP 5 — CLUSTERING
# ════════════════════════════════════════════════
if st.session_state['step'] >= 5 and st.session_state['X_scaled'] is not None:
    st.divider()
    st.header("Step 5 — Clustering")

    if st.session_state['labels'] is None:
        X_scaled     = st.session_state['X_scaled']
        feature_cols = st.session_state['feature_cols']

        with st.status("Clustering...", expanded=True) as status:
            st.write("Evaluating k=2 to k=8 (capped at 5 for interpretability)...")
            best_k, k_range, inertias, sil_scores = auto_select_k(X_scaled)
            st.write(f"✓ Auto-selected k={best_k}")
            st.write("Fitting final model + stability check (10 runs)...")
            labels, sil, mean_sil, std_sil = cluster(X_scaled, best_k)
            st.write(f"✓ Silhouette: {sil:.3f} | Stability std: {std_sil:.4f}")
            status.update(label="Step 5 — Clustering complete ✅", state="complete", expanded=False)

        st.session_state.update({
            'labels': labels, 'best_k': best_k,
            'k_range': k_range, 'inertias': inertias, 'sil_scores': sil_scores,
            'sil_score': sil, 'sil_std': std_sil,
            'step': 6
        })
        st.rerun()

    else:
        labels       = st.session_state['labels']
        best_k       = st.session_state['best_k']
        sil          = st.session_state['sil_score']
        std_sil      = st.session_state['sil_std']
        X_scaled     = st.session_state['X_scaled']
        feature_cols = st.session_state['feature_cols']

        sizes = dict(pd.Series(labels).value_counts().sort_index())
        st.caption(
            f"k={best_k} · silhouette={sil:.3f} · stability std={std_sil:.4f} · "
            f"sizes: {sizes}"
        )
        with st.expander("Elbow & silhouette plots", expanded=False):
            fig = plot_elbow_silhouette(
                st.session_state['k_range'], st.session_state['inertias'],
                st.session_state['sil_scores'], best_k
            )
            st.pyplot(fig); plt.close()
        with st.expander("Cluster sizes", expanded=False):
            fig = plot_cluster_sizes(labels)
            st.pyplot(fig); plt.close()


# ════════════════════════════════════════════════
# STEP 6 — CLUSTER PROFILES
# ════════════════════════════════════════════════
if st.session_state['step'] >= 6 and st.session_state['labels'] is not None:
    st.divider()
    st.header("Step 6 — Cluster Profiles")

    if st.session_state['deviation_df'] is None:
        features_df  = st.session_state['features_df']
        X_scaled     = st.session_state['X_scaled']
        feature_cols = st.session_state['feature_cols']
        labels       = st.session_state['labels']
        cid_col      = st.session_state['cid_col']

        with st.status("Computing profiles...", expanded=True) as status:
            deviation_df, profile_df = cluster_deviation_profiles(
                features_df, labels, feature_cols, cid_col
            )
            descriptions = describe_all_clusters(deviation_df)
            st.write("✓ Deviation profiles computed")
            importances     = global_feature_importance(X_scaled, labels, feature_cols)
            per_cluster_imp = per_cluster_importances(X_scaled, labels, feature_cols)
            st.write("✓ Feature importance computed")
            status.update(label="Step 6 — Profiles complete ✅", state="complete", expanded=False)

        st.session_state.update({
            'deviation_df':    deviation_df,
            'profile_df':      profile_df,
            'descriptions':    descriptions,
            'importances':     importances,
            'per_cluster_imp': per_cluster_imp,
            'step':            7
        })
        st.rerun()

    else:
        deviation_df = st.session_state['deviation_df']
        profile_df   = st.session_state['profile_df']
        feature_cols = st.session_state['feature_cols']

        st.caption("Deviation profiles and feature importance computed")
        with st.expander("Deviation heatmap", expanded=False):
            st.caption("Red = above global average, blue = below. Values in std units.")
            fig = plot_deviation_heatmap(deviation_df, feature_cols)
            st.pyplot(fig); plt.close()
        with st.expander("Raw cluster profiles", expanded=False):
            st.dataframe(profile_df, use_container_width=True)


# ════════════════════════════════════════════════
# FINAL SUMMARY
# ════════════════════════════════════════════════
if st.session_state['step'] >= 7 and st.session_state['deviation_df'] is not None:
    features_df     = st.session_state['features_df']
    X_scaled        = st.session_state['X_scaled']
    feature_cols    = st.session_state['feature_cols']
    labels          = st.session_state['labels']
    cid_col         = st.session_state['cid_col']
    deviation_df    = st.session_state['deviation_df']
    profile_df      = st.session_state['profile_df']
    descriptions    = st.session_state['descriptions']
    importances     = st.session_state['importances']
    per_cluster_imp = st.session_state['per_cluster_imp']
    best_k          = st.session_state['best_k']

    st.divider()
    st.subheader("Final Summary")
    for cluster_id in deviation_df.index:
        desc     = descriptions.get(cluster_id, '')
        size     = profile_df.loc[cluster_id, 'Size']
        pct      = profile_df.loc[cluster_id, 'Size_Pct']
        top_feat = top_differentiator(X_scaled, labels, feature_cols, cluster_id)
        st.markdown(
            f"**Cluster {cluster_id}** ({size:,} customers, {pct}%)  \n"
            f"→ {desc}  \n"
            f"→ Top differentiator: `{top_feat}`"
        )

    with st.expander("Pairplot by cluster", expanded=False):
        st.caption("Top 5 most distinctive features. Colored by cluster.")
        with st.spinner("Rendering pairplot..."):
            fig = plot_pairplot(features_df, labels, feature_cols)
            st.pyplot(fig); plt.close()

    with st.expander("Feature importance — overall", expanded=False):
        st.caption("Which features most separate all clusters from each other.")
        fig = plot_global_importance(importances)
        st.pyplot(fig); plt.close()

    with st.expander("Feature importance — per cluster", expanded=False):
        st.caption("Top features distinguishing each cluster from all others (one-vs-rest).")
        fig = plot_per_cluster_importance(per_cluster_imp, feature_cols, best_k)
        st.pyplot(fig); plt.close()

    st.divider()
    st.subheader("Export")
    result_df = features_df.copy()
    result_df['Cluster']     = labels
    result_df['Description'] = result_df['Cluster'].apply(
        lambda c: descriptions.get(c, '')
    )

    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇ Customer segments",
        result_df.to_csv(index=False).encode(), "customer_clusters.csv", "text/csv")
    c2.download_button("⬇ Cluster profiles",
        profile_df.to_csv().encode(), "cluster_profiles.csv", "text/csv")
    c3.download_button("⬇ Deviation profiles",
        deviation_df.to_csv().encode(), "cluster_deviations.csv", "text/csv")

    st.divider()
    if st.button("🔄 Start over with a new dataset"):
        for key in list(st.session_state.keys()):
            st.session_state[key] = None
        st.session_state['step'] = 1
        st.rerun()
