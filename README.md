<div align="center">


<h1>Causality-Guided Proactive Research Agents<br>for Personalized Medication Recommendation</h1>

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

![MedDR framework](framework.png)

## Full Pipeline

Run all commands from the repository root.

### Step 1. Install Dependencies

Requires Python 3.9+ and local Qwen3-8B weights at `models/qwen3-8b`.

```bash
python -m pip install -e .
```

Set `MEDDR_RETRIEVER_MODEL` (model), `MEDDR_RETRIEVER_ENDPOINT` (complete HTTPS chat-completions endpoint), and `MEDDR_RETRIEVER_KEY` (credential). Use a service approved for patient-specific queries and keep credentials outside version control.

### Step 2. Preprocess EHR Data

Place authorized MIMIC-III data and mapping resources in `data/raw/`, then run:

```bash
python data/process.py --raw-dir data/raw --output-dir data/ready
```

<details>
<summary><strong>Required data and mappings</strong></summary>

```text
DIAGNOSES_ICD.csv
PROCEDURES_ICD.csv
PRESCRIPTIONS.csv
D_ICD_DIAGNOSES.csv
D_ICD_PROCEDURES.csv
ndc2RXCUI.txt
ndc2atc_level4.csv
idx2SMILES.pkl
drug-atc.csv
drug-DDI.csv
```

`ndc2RXCUI.txt` is a dictionary literal; `ndc2atc_level4.csv` contains `RXCUI` and `ATC4`; `idx2SMILES.pkl` maps ATC-3 codes to SMILES strings. Load only trusted pickle files.

Outputs include patient splits, vocabularies, molecular features, and `ddi_A_final.pkl`. DDI indices must match the medication vocabulary. Vocabulary construction uses the full cohort; model fitting uses only training patients. MIMIC-IV requires a separate raw-table adapter.

</details>

### Step 3. Generate Deep-Model Probabilities

Export frozen visit-level probabilities from SafeDrug, MoleRec, DEPOT, or MedAlign. SafeDrug is included; other recommenders require their own implementation. All outputs must share the processed vocabulary, patient splits, and visit order.

<details>
<summary><strong>Prediction format and SafeDrug example</strong></summary>

Each patient has `patient_id` and `visits`; each visit has `visit_id` and `predicted` pairs of `[medication_id, probability]` covering the complete vocabulary. Patient and visit IDs are positional; medication IDs index `voc_final.pkl`. Save outputs as `outputs/base_model/{train,test}_predictions.json`.

Train SafeDrug, then export probabilities from the selected checkpoint:

```bash
python -m Deep_Model.main_SafeDrug \
  --mode train \
  --data-dir data/ready \
  --checkpoint outputs/safedrug/best.pt
```

```bash
for split in train test; do
  python -m Deep_Model.main_SafeDrug \
    --mode predict \
    --data-dir data/ready \
    --checkpoint outputs/safedrug/best.pt \
    --split "$split" \
    --output "outputs/base_model/${split}_predictions.json"
done
```

</details>

### Step 4. Prepare MedDR Inputs

Provide `data/ready/medication_names.json`, mapping every ATC-3 vocabulary code to a unique readable class name, then build visit inputs:

```bash
for split in train test; do
  python LLM/prepare_inputs.py \
    --data-dir data/ready \
    --predictions "outputs/base_model/${split}_predictions.json" \
    --medication-names data/ready/medication_names.json \
    --split "$split" \
    --output "data/LLM-data/${split}.jsonl"
done
```

Inputs include prior history and similar visits from other training patients. Only training files contain target labels. DDI constraints are loaded from `data/ready/ddi_A_final.pkl`. Full-cohort evaluation must also include baseline-only visits, using the base recommender's threshold of `0.5`.

<details>
<summary><strong>Validate inputs</strong></summary>

```bash
python -m meddr.validate_data \
  --data data/LLM-data/train.jsonl \
  --mode training

python -m meddr.validate_data \
  --data data/LLM-data/test.jsonl \
  --mode inference
```

</details>

### Step 5. Run Online Research and GRPO Training

Train the Questioner online:

```bash
bash LLM/train_online.sh --max-updates 100 --output-dir outputs/meddr
```

Run inference with the saved adapter:

```bash
python -m meddr.infer \
  --adapter-path outputs/meddr/adapter-final \
  --output-file outputs/meddr/predictions.jsonl
```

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
