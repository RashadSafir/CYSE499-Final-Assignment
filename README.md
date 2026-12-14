# CYSE499-Final-Assignment

The purpose of this assignment is to classify movie reviews as negative (0) or positive (1). I did this using a frozen pretrained encoder (`BAAI/bge-small-en-v1.5`) with a logistic regression head. If reviews are longer than the token limit for the encoder, they would be split into 510-token chunks with the embeddings being averaged.

## Repository Structure
- `stage1_notebook.ipynb` - has the full pipeline: embedding, cross-validation, final training, checkpoint saving, public test prediction and evaluation (with sections S1-S6 in Markdown after)
- `stage2_notebook.ipynb` - loads the Stage 1 checkpoint (no retraining), predicts and evaluates `hidden_test.csv` (with Sections S1-S5 in Markdown) 
- `model_checkpoint/` - everything needed to reload the model without retraining
    - `encoder/` - bge-small encoder + tokenizer
    - `head/head.joblib` - trained logistic regression head
    - `config/settings.json` - embedding strat and hyperparameters
- `public_test_predictions.csv` - predictions on `public_test.csv` (`id, predicted_label`)
- `hidden_test_predictions.csv` - predictions on `hidden_test.csv` (`id, predicted_label`)
- `embeddings/` - cached training embeddings (skips the slow embedding step when doing re-runs)
- `cv_results.csv` - cross-validation results for all 16 settings
- `data/` - `train.csv`, `public_test.csv`, `hidden_test.csv`

## Setup
This requires `Python 3.12+` and `Git LFS` (the encoder weights are stored with LFS).

```bash
git lfs install
git clone https://github.com/RashadSafir/CYSE499-Final-Assignment.git
cd CYSE499-Final-Assignment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running
Open `stage1_notebook.ipynb`, then select the `.venv` kernel, and run ``Restart -> Run All``. It runs on the CPU only. The first run would download the encoder (which is about 130 MB). The cached training embeddings load from `embeddings/`, and embedding the public test takes a few minutes. For Stage 2, open `stage2_notebook.ipynb` and run ``Restart -> Run All``. This loads the Stage 1 checkpoint and predicts `hidden_test.csv`, which does end up taking a few minutes. 

## Reloading the model without retraining
Cell 8 of `stage1_notebook.ipynb` (and Cell 1 of `stage2_notebook.ipynb`) loads the encoder, tokenizer, and head from `model_checkpoint/`, embeds the new reviews with `embed_chunked`, and predicts with the loaded head. 