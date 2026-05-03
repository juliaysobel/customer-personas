# Customer Persona Clustering Tool

A data-driven customer segmentation tool that takes any transaction-level dataset and outputs behavioral customer clusters automatically.

**Current version:** v2.2  
**Deployed:** https://customer-personas.streamlit.app/
**Status:** WIP - functional and tested on retail and restaurant datasets, v3 (with UI and LLM use) in planning  

---

## Background and Motivation

In previous UXR experience, customer personas were developed through researcher interpretation of qualitative interviews. This process is psychologically rich, capturing motivations and nuance, but is slow and difficult to scale.

This project explores whether a data-driven baseline can complement that process. The idea is that ML finds the behavioral groups at scale and qualitative research layers in the motivational depth, each process complementing the other.

V1 was a class project using basic RFM (Recency, Frequency, Monetary) clustering on a UK retail dataset. V2 (current) extends that into a general pipeline that works across industries and datasets, with richer features, automated k selection, and a deployable UI.

---

## What It Does

Upload a CSV or Excel transaction file. The tool:

1. Detects your column schema automatically and suggests mappings
2. Runs an exploratory scan to surface high-variance and correlated columns
3. Engineers behavioral features per customer (recency, frequency, spend patterns, timing patterns)
4. Reduces redundant features and scales for clustering
5. Auto-selects the number of clusters using silhouette scoring (capped at 5 for interpretability)
6. Outputs cluster profiles, deviation heatmaps, pairplots, and feature importance charts
7. Generates plain English descriptions of each cluster -- no ML knowledge needed to read the results

**Supported formats:** CSV, Excel (single or multi-sheet)  
**Required columns:** A customer identifier, a transaction date, and a transaction value  
**Not supported:** Pre-aggregated datasets (one row per customer), survey data, profile tables

---

## Known Limitations

**Transaction-level data only**: the pipeline aggregates raw event logs per customer. If that aggregation has already been done upstream, the feature engineering step cannot run.

**RFM-derived features**: the default feature set covers spend level, consistency, recency, frequency, and timing patterns. It does not capture category preference, sequential behavior, or social/relational signals out of the box. Some of this is addressable via optional enrichment columns; the rest is a v3 direction.

**k is capped at 5**: Enforced for interpretability. Datasets with more than 5 natural groups will underfit. This is a deliberate product decision: persona clustering is most useful when the output is small enough for a team to act on, but sub-grouping can be explored later.

**Post-aggregation correlation**: The exploratory scan runs on raw data. Two columns that look uncorrelated at transaction level may produce correlated aggregated features. The reduction step handles this, but the scan cannot predict it upfront.

---

## What's Next (v3)

- **LLM-assisted feature suggestion**: Send column schema to an LLM to suggest domain-specific features, especially for niche industries where RFM defaults miss key behavioral signals
- **Sequential/temporal pattern features**: Capture order and spacing of events per customer (escalating engagement, declining activity, weekly rhythms)
- **Pre-aggregated data support**: Detect one-row-per-customer format and route to a direct clustering path
- **AI-assisted cluster interpretation**: Current interpretation depends on pre-defined labels relative to global means. LLMs can later check combine labels to form accurate descriptions 
- **Full project documentation**: Methodology write-up comparing v1 baseline to v2 pipeline, with results across all tested datasets

---

## Version History

| Version | Description |
|---|---|
| v1 | Original class project -- basic RFM clustering, manual k, K-Means + GMM, fixed random seed |
| v2.1 | First pipeline refactor -- modular functions, basic automation (intermediate, not published) |
| v2.2 | Current -- rich features, auto k, deviation profiles, rule-based descriptions, exploratory analysis, extra numeric cols, k cap, no random_state, Streamlit UI |

---

## AI Transparency

This project was built with significant AI assistance. Claude (Anthropic) was used throughout: writing and iterating on Python and Streamlit code, debugging, explaining ML concepts, interpreting clustering results, and writing documentation.

The ideas, design decisions, domain framing, and initial Python notebook reference  were my own. AI was used to accelerate implementation while I focused on methodology, interpretation, and product thinking.

---

## Project Structure

```
├── app_v2.py                 # Streamlit UI
├── persona_pipeline_v2.py    # Core pipeline functions
├── requirements.txt          # Dependencies
├── personas_V2_test.ipynb    # Development + test notebook (Colab)
└── README.md
```

---

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app_v2.py
```

Opens at http://localhost:8501