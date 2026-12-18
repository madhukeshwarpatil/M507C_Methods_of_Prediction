# M507 Methods of Prediction – Individual Project

**Predicting late arrivals of Deutsche Bahn long-distance trains with a neural network**

## Overview
The notebook builds an end-to-end Keras pipeline that predicts, when an ICE/IC/EC train leaves a station, whether it will reach the next stop **6 or more minutes late** (DB's punctuality threshold). The model is compared against the naive rule "late if the previous stop was 6+ min late".

## Files
| File | Purpose |
|---|---|
| `M507_DB_Delays_Final.ipynb` | Main notebook with all outputs |
| `M507_DB_Delays_Final.html` | HTML export for Canvas submission |
| `experiment_results_log.txt` | Raw results of the 15 experiment runs (3 seeds each) |

## Dataset
- **Source:** Deutsche Bahn open timetable and delay data, November 2026, collected by piebro (CC BY 4.0)
- **Direct URL:** https://huggingface.co/datasets/piebro/deutsche-bahn-data/resolve/main/monthly_processed_data/data-2026-11.parquet
- **Scope:** 235,582 long-distance stops, of which 199,850 are arrivals used for modelling
- **Split by date:** train 1–20 Nov (136,150), validation 21–25 Nov (32,681), test 26–30 Nov (31,019)

## Notebook structure
1. **Problem statement:** business problem, data collection, ML formulation
2. **Data exploration** (training set only): class balance, drift, data quality issues, metric choice
3. **Preprocessing and feature engineering:** previous-stop delay, delay trend, planned travel time, cyclic hour, station embedding
4. **Best model:** Keras network with a station embedding (16) and two hidden layers (64 → 32, ReLU, dropout 0.3), Adam, early stopping
5. **Experiments:** 14 one-change variants of the best model (3 seeds each, mean ± std)
6. **Test evaluation:** metrics, confusion matrix, error analysis
7. **Explainability and discussion:** permutation importance, strengths, limitations, recommendations, deployment, references

## Key results (unseen test set)
| Model | ROC-AUC | F1 | Accuracy |
|---|---|---|---|
| Neural network | **0.941** | **0.863** | **87.7%** |
| Naive rule | 0.919 | 0.855 | 86.9% |

The network makes 238 fewer wrong forecasts than the naive rule over five days. Most of that gain comes from the uncertain "grey zone", where the previous delay was 3–8 minutes.

## How to run
1. Open `M507_DB_Delays.ipynb` in Google Colab or Jupyter.
2. Install the requirements if they are missing: `pip install tensorflow pandas pyarrow fsspec aiohttp scikit-learn matplotlib`
3. Run all cells. The data is read directly from the URL, with no manual download (about 15 s for the download, under 1 min to train on CPU).
4. Export to HTML: `jupyter nbconvert --to html M507_DB_Delays.ipynb`

Seeds are fixed (`keras.utils.set_random_seed(1)`). Small differences in the last decimal place can still occur between machines.

## Constraints met
- Keras/TensorFlow neural network on tabular data
- At least 10 experiment configurations (14 reported) in one table
- Notebook under 20,000 characters (19,930)
- Dataset is new (not used in module exercises), with a direct URL included
- Harvard references included
