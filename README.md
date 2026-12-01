<div align="center">

<h1>Causality-Guided Proactive Research Agents for Personalized Medication Recommendation</h1>

<p><strong>
  Xiaoyan Zhao<sup>1</sup>, Xiang Li<sup>2</sup>, Zipeng Zhan<sup>2</sup>, Chunyuan Zheng<sup>2</sup>,<br>
  Yang Zhang<sup>1,&dagger;</sup>, Weihao Liu<sup>3</sup>, Haoxuan Li<sup>2,&dagger;</sup>, Tat-Seng Chua<sup>1</sup>
</strong></p>

<p>
  <sup>1</sup>National University of Singapore &nbsp;&nbsp;
  <sup>2</sup>Peking University &nbsp;&nbsp;
  <sup>3</sup>Renmin University of China
</p>

<p><sup>&dagger;</sup>Corresponding authors</p>

</div>

## Abstract

Medication recommendation aims to support accurate, safe, and personalized prescribing from electronic health records. Existing retrieval-augmented approaches often select evidence by semantic relevance rather than its utility for resolving medication uncertainty. MedDR reformulates this task as proactive deep research: a Planner develops patient-specific research objectives, a Questioner iteratively requests decision-relevant evidence from a frozen Retriever, and a Reporter updates uncertain medication recommendations under drug-drug interaction constraints. Counterfactual evidence interventions estimate the contribution of each research step through a necessity-and-sufficiency-inspired reward, which trains the Questioner with group relative policy optimization. The framework combines frozen deep-model predictions with evidence-grounded, personalized decision refinement.

Datasets and pretrained weights are not distributed. For research use only.

## Framework

<p align="center">
  <img src="framework.png" alt="Overview of MedDR" width="95%">
</p>

## Full Pipeline

Run all commands from the repository root.

### Step 1 — Install Dependencies

Install the dependencies listed in `pyproject.toml` with Python 3.9 or later:

```bash
python -m pip install -e .
```

Place local Qwen3-8B weights at `models/qwen3-8b`. Configure the Retriever through `MEDDR_RETRIEVER_MODEL`, `MEDDR_RETRIEVER_ENDPOINT` (complete HTTPS chat-completions URL), and `MEDDR_RETRIEVER_KEY`. Use an approved service for patient-specific queries; do not commit credentials.

### Step 2 — Preprocess the EHR Data

Place authorized MIMIC-III tables and mapping resources in `data/raw/`, then preprocess them:

```bash
python data/process.py --raw-dir data/raw --output-dir data/ready
```

Processed records, vocabularies, molecular features, and the DDI matrix are saved to `data/ready/` for the following steps. MIMIC-IV requires a separate raw-table adapter.

<details>
<summary><strong>Input files</strong></summary>

```text
data/raw/
├── DIAGNOSES_ICD.csv
├── D_ICD_DIAGNOSES.csv
├── PROCEDURES_ICD.csv
├── D_ICD_PROCEDURES.csv
├── PRESCRIPTIONS.csv
├── ndc2RXCUI.txt
├── ndc2atc_level4.csv
├── idx2SMILES.pkl
├── drug-atc.csv
├── drug-DDI.csv
└── medication_names.json
```

`medication_names.json` is a separately supplied ATC-3 code-to-class-name dictionary for Step 4, not an output of `process.py`. It must cover the medication vocabulary with unique readable names.

`ndc2RXCUI.txt` contains a dictionary literal; `ndc2atc_level4.csv` contains `RXCUI` and `ATC4`; `idx2SMILES.pkl` maps ATC-3 codes to SMILES strings. Load only trusted pickle files.

</details>

### Step 3 — Generate Deep-Model Probabilities

MedDR takes frozen probabilities from a medication recommender, such as SafeDrug, MoleRec, DEPOT, or MedAlign. This repository includes SafeDrug; other models use their respective implementations. The following commands use SafeDrug as an example:

```bash
python -m Deep_Model.main_SafeDrug \
  --mode train \
  --data-dir data/ready \
  --checkpoint outputs/safedrug/best.pt

for split in train test; do
  python -m Deep_Model.main_SafeDrug \
    --mode predict \
    --data-dir data/ready \
    --checkpoint outputs/safedrug/best.pt \
    --split "$split" \
    --output "data/LLM-data/SafeDrug_${split}_predictions.json"
done
```

The probability files are saved as `data/LLM-data/SafeDrug_train_predictions.json` and `SafeDrug_test_predictions.json`.

Each patient has `patient_id` and `visits`; each visit has `visit_id` and `predicted` pairs of `[medication_id, probability]` for the full vocabulary. Patient/visit indices and medication IDs must match the processed records and vocabulary.

### Step 4 — Prepare Personalized Visit Context

Combine the probabilities with prior history and similar visits from other training patients. For another base model, replace the prediction filenames below:

```bash
for split in train test; do
  python LLM/prepare_inputs.py \
    --data-dir data/ready \
    --predictions "data/LLM-data/SafeDrug_${split}_predictions.json" \
    --medication-names data/raw/medication_names.json \
    --split "$split" \
    --output "data/LLM-data/${split}.jsonl"
done
```

This generates `data/LLM-data/train.jsonl` and `test.jsonl`; only the training file contains target labels. DDI constraints are read from `data/ready/ddi_A_final.pkl` when MedDR loads these inputs.

### Step 5 — Train and Run MedDR

Run the Planner-Questioner-Retriever-Reporter workflow and optimize the Questioner with online GRPO:

```bash
bash LLM/train_online.sh \
  --train-data data/LLM-data/train.jsonl \
  --max-updates 100 \
  --output-dir outputs/meddr
```

The trained adapter is saved to `outputs/meddr/adapter-final`. Use it for inference on the prepared test visits:

```bash
python -m meddr.infer \
  --input-data data/LLM-data/test.jsonl \
  --adapter-path outputs/meddr/adapter-final \
  --output-file outputs/meddr/predictions.jsonl
```

Recommendations are saved to `outputs/meddr/predictions.jsonl`. For full-cohort evaluation, retain the base model's decisions at threshold `0.5` for visits without boundary medications.

## Citation

```bibtex
@misc{zhao2027meddr,
  title={Causality-Guided Proactive Research Agents for Personalized Medication Recommendation},
  author={Zhao, Xiaoyan and Li, Xiang and Zhan, Zipeng and Zheng, Chunyuan and Zhang, Yang and Liu, Weihao and Li, Haoxuan and Chua, Tat-Seng},
  year={2027}
}
```

## Acknowledgements

We follow a data preprocessing approach similar to [GiantMed](https://github.com/lvhangkenn/GiantMed), adapt it for MedDR, and thank its authors for making their code publicly available.
