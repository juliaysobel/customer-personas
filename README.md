# Customer Persona Clustering Tool

A data-driven customer segmentation tool that takes any transaction-level dataset and outputs behavioral customer clusters automatically. 

Built as a personal project extending work done in a postgraduate AI program, grounded in prior experience doing UX research.

**Live demo:** *(coming soon — deploying shortly)*  
**Current version:** v2.2  
**Status:** WIP (!) - v2.2 functional and tested on retail and restaurant datasets, v3 in planning

---

## What It Does

The goal is to surface meaningful customer personas from behavioral data alone, as a scalable starting point for deeper qualitative research or business strategy.

Upload a CSV or Excel transaction file. The tool:

1. Detects your column schema automatically and suggests mappings
2. Runs an exploratory scan to surface high-variance and correlated columns before feature engineering
3. Engineers behavioral features per customer (recency, frequency, spend patterns, temporal patterns)
4. Reduces redundant features and scales for clustering
5. Auto-selects the number of clusters using silhouette scoring (capped at 5 for interpretability)
6. Outputs cluster profiles, deviation heatmaps, pairplots, and feature importance charts
7. Generates plain English descriptions of each cluster — no ML knowledge needed to read the results

---

## Background

In a previous UX research internship, customer personas were developed through researcher interpretation based on qualitative interviews.

This process is psychologically rich, providing insights into the common motivators based on human understanding and observation, but is slow and difficult to scale. 

This project explores whether a data-driven baseline can complement that process by using ML to find the behavioral groups at scale, supported by motivational observations.

V1 was done as a class project, using basic RFM (Recency, Frequency, Monetary) clustering on a UK retail dataset. 
V2 (current) extends that into a general pipeline that works across industries and datasets, with richer features (still based on RFM), automated k selection, and a deployable UI.

---

## Who It's For

- UX researchers who want a data-driven starting point or evidence
- Analysts or small business owners who want to understand their customer base without writing ML code
- Anyone with transaction-level data and a question about who their customers actually are

---

## How to Use (V2)

**Supported formats:** CSV, Excel (single or multi-sheet - sheet picker shown automatically if multiple)  
**Required columns:** A customer identifier, a transaction date, and a transaction value  
**Not supported:** Pre-aggregated datasets (one row per customer), survey data, profile tables

---

## Features

**Ingestion**
- Auto schema detection: guesses column roles from names and dtypes, pre-fills mappings

**Feature engineering**
- RFM + temporal patterns: weekend vs. weekday, morning vs. evening, active day spread
- Optional: categorical diversity scores, boolean/flag rates, extra numeric aggregations

**Clustering**
- Auto k-selection: silhouette-based, capped at 5, only increases k if improvement >= 0.02
- Feature reduction: drops low-variance and highly correlated features before clustering

**Output**
- Per-cluster deviation profiles: how each cluster differs from the global average (std units)
- Rule-based plain English descriptions: generated from deviation rules, no LLM required
- Global feature importance: what separates all clusters + per-cluster importance (one-vs-rest)

---

## Version History

| Version | Description |
|---|---|
| v1 | Original class project - basic RFM clustering, manual k, K-Means + GMM, fixed random seed |
| v2.1 | First pipeline refactor - modular functions, basic automation (intermediate, not published) |
| v2.2 | Current - rich features, auto k, deviation profiles, rule-based descriptions, widgets, exploratory analysis, extra numeric cols, k cap, no random_state, Streamlit UI |

---

## Known Limitations & What's Next (v3)

- Limitations: fixed cap for k, RFM-based feature engineering, transaction-level data only 
- **LLM-assisted feature suggestion**: send column schema to an LLM to suggest domain-specific features, especially for niche industries where RFM defaults miss key behavioral signals
- **Sequential/temporal pattern features**: capture order and spacing of events per customer (escalating engagement, declining activity, weekly rhythms)
- **Pre-aggregated data support**: detect one-row-per-customer format and route to a direct clustering path
- **Full project documentation**: methodology write-up comparing v1 baseline to v2 pipeline, with results across all tested datasets

Further: a hybrid approach connecting ML-derived clusters to qualitative research; using cluster output as sampling frames for targeted interviews, combining behavioral patterns at scale with motivational depth from qualitative methods.

---

## AI Transparency

This project was built with significant AI assistance. Claude (Anthropic) was used throughout:

- Writing and iterating on all Python code (pipeline functions, Streamlit UI)
- Debugging errors and explaining ML concepts during development
- Interpreting clustering results across datasets
- Writing the README and project documentation

The ideas, design decisions, domain framing (UXR + ML), and testing were my own. AI was used in accelerating implementation while I focused on the methodology, interpretation, and product thinking. 

---

## Project Structure

```
├── app_v2.py                        # Streamlit UI
├── persona_pipeline_v2.py           # Core pipeline functions
├── requirements.txt                 # Dependencies
├── personas_V2_test.ipynb # Development + test notebook (Colab)
├── testing_log.md                   # Dataset test results and findings
└── README.md                        
```

---

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app_v2.py
```

Opens at http://localhost:8501