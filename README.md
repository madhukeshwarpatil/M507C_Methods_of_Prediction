# M507 Methods of Prediction – Individual Project

**Predicting late arrivals of Deutsche Bahn long-distance trains with a neural network**

## Overview
The notebook builds an end-to-end Keras pipeline that predicts, when an ICE/IC/EC train leaves a station, whether it will reach the next stop **6 or more minutes late** (DB's punctuality threshold). The model is compared against the naive rule "late if the previous stop was 6+ min late".

## Files
| File | Purpose |
|---|---|
| `M507_DB_Delays.ipynb` | Main notebook with all outputs |
| `M507_DB_Delays.html` | HTML export for Canvas submission |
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

## Experiments
Each experiment changes **one** design decision of the best model. Everything else stays fixed. Every configuration was trained with 3 random seeds and compared on validation ROC-AUC (mean ± std).

**Best model (reference):** embedding (16) + Dense 64 → 32, ReLU, dropout 0.3, Adam lr 1e-3, batch 512, early stopping.
Result: AUC **0.9385 ± 0.0002**, F1 0.858, accuracy 87.6%, 21 s training.

**Experiment 1: Remove the previous-stop delay features**
Result: AUC falls to 0.7336, F1 0.642, accuracy 67.4%. This is by far the biggest drop. The delay at the previous stop is the key signal, because delay carries over from stop to stop.

**Experiment 2: Remove station information (no embedding, no one-hot)**
Result: AUC 0.9285 (−0.010), F1 0.848. Some stations are systematically more delay-prone, and the embedding learns this.

**Experiment 3: Increase the learning rate to 1e-2**
Result: AUC 0.9367. The steps are too large, so training stops at a worse point.

**Experiment 4: Remove dropout**
Result: AUC 0.9369. The model overfits sooner (early stopping kicks in after ~14 epochs), showing that dropout regularises usefully.

**Experiment 5: Use tanh instead of ReLU**
Result: AUC 0.9370, and training takes 44 s instead of 21 s. tanh saturates, so gradients are smaller and learning is slower.

**Experiment 6: Remove early stopping (fixed 40 epochs)**
Result: AUC 0.9377. The model trains past its best epoch and starts to overfit.

**Experiment 7: Use SGD with momentum instead of Adam**
Result: AUC 0.9381, but it needs all 60 epochs (56 s). Adam converges faster and slightly better.

**Experiment 8: Add batch normalisation**
Result: AUC 0.9382. No benefit: the inputs are already standardised and the network is shallow.

**Experiment 9: Go deeper (128 → 64 → 32)**
Result: AUC 0.9382. Slightly worse. Extra depth adds nothing for this amount of signal.

**Experiment 10: Use a smaller batch size (128)**
Result: AUC 0.9382, and training is more than 2× slower (50 s). No gain.

**Experiment 11: Use a single hidden layer (64)**
Result: AUC 0.9383. Slightly worse than two layers, so two layers is the best depth.

**Experiment 12: Remove the delay-trend feature**
Result: AUC 0.9384, essentially no effect. This is an honest negative result: the network already sees the recent delay.

**Experiment 13: Go wider (128 → 64)**
Result: AUC 0.9386. A tie within seed noise, but with about twice the parameters, so the smaller model is kept (Occam's razor).

**Experiment 14: One-hot encode stations instead of using an embedding**
Result: AUC 0.9388. A tie within about one seed standard deviation, but it needs about 21k weights against about 9k for the whole embedding model, and it would not scale to DB's thousands of stations. The embedding is kept.

**Conclusion:** features matter far more than architecture. No single change beats the best model. The two ties (13, 14) are more expensive, so the simpler best model is kept.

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
- Notebook under 20,000 characters (19,812)
- Dataset is new (not used in module exercises), with a direct URL included
- Harvard references included
