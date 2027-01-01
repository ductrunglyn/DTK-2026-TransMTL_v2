# TransMTL++: Vietnamese news summarization and keyphrase extraction with an ontology-grounded knowledge graph

![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
![PyTorch 2.8.0](https://img.shields.io/badge/PyTorch-2.8.0-ee4c2c)
![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76b900)

## Description

Given a Vietnamese news article, TransMTL++ produces a **summary** and a **list of keyphrases**. This repository contains the code of *TransMTL++: a multi-task model with an ontology-grounded knowledge graph for joint Vietnamese news summarization and keyphrase extraction*. The system has two parts:

- **TransMTL**, a multi-task Transformer trained from scratch on the training articles. It generates several candidate summaries and keyphrase lists for each article. No pretrained language model is used as its backbone.
- **OntoKG**, a knowledge graph built from the training articles and their keyphrases. One graph network reads the graph of an article and scores its phrases and its sentences. The phrase scores decide the keyphrases, and both kinds of scores decide the summary.

TransMTL can also be run alone, as the baseline.

## Contents

1. [Dataset information](#dataset-information)
2. [Code information](#code-information)
3. [Requirements](#requirements)
4. [Installation](#installation)
5. [Usage instructions](#usage-instructions)
6. [Reproducing the ablations](#reproducing-the-ablations)
7. [Methodology](#methodology)
8. [Configuration](#configuration)
9. [Troubleshooting](#troubleshooting)
10. [Citation](#citation)
11. [License and contributing](#license-and-contributing)

## Dataset information

**Download:** [VN-News on Mendeley Data](https://doi.org/10.17632/4tgx3wm6m3.1), DOI `10.17632/4tgx3wm6m3.1`. A copy that is already split is in a [Google Drive folder](https://drive.google.com/drive/folders/1crU4gcElwFOpH0EFTAT-8VbaEEbtGVMd?usp=sharing). The commands are in [Data](#data).

The corpus contains 32,521 Vietnamese news articles collected by the authors from online newspapers. Each article comes with a reference summary and reference keyphrases. The keyphrases were provided by the source and supplemented automatically so that every article has them.

| File | Articles | Use |
|---|---:|---|
| `VN-News` on Mendeley Data (`VN-News-Full.csv` on Google Drive) | 32,521 | whole corpus |
| `data/split/train.csv` | 19,513 | training |
| `data/split/val.csv` | 6,504 | validation |
| `data/split/test.csv` | 6,504 | test |
| `data/split/trainval.csv` | 26,017 | training + validation, used to build the tokenizer |

The files are UTF-8 CSV files with one article per row. The main columns are:

| Column | Content | Example |
|---|---|---|
| `title` | Title | `Lịch thi lớp 10 của 63 tỉnh, thành` |
| `summary` | Reference summary | `Lịch thi lớp 10 đã được công bố...` |
| `content` | Article text | `Hầu hết địa phương tổ chức thi...` |
| `publish_time` | Publication date (missing for 1,246 articles; several date formats) | `2025-05-20` |
| `topic` | List of topic labels | `['con_nguoi', 'giao_duc']` |
| `cleaned_keywords` | Reference keyphrases, separated by commas | `lịch thi, tuyển sinh lớp 10` |
| `article_id` | Article identifier, only in `data/split/` | `art_000123` |

- The other columns (`keywords`, `keywords_list`, `removed_keywords`) are earlier stages of the keyphrase cleaning and are not used.
- The topic labels mean: `con_nguoi` people, `khoa_hoc` science, `kinh_te` economy, `giao_duc` education, `chinh_tri` politics, `y_te` health, `moi_truong` environment.
- On average an article has 662 words, a summary 31 words, and there are 4.2 keyphrases per article (words separated by spaces).

**Terms of use.** The dataset is released under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license; please cite it as shown in [Citation](#citation). The article texts belong to the newspapers that published them.

## Code information

```
split_dataset.py                 Train/validation/test split

transmtl/                        TransMTL and the OntoKG scorer
├── run_pipeline.py              Entry point of TransMTL: pretraining, training, decoding
├── pretrain.py                  Self-pretraining on the training articles
├── train.py, trainer.py         Multi-task training
├── model.py                     Encoder, MMoE, summary decoder with copying, keyphrase decoder
├── select_summary_decoding.py   Decoding settings chosen on validation
├── keyword_voting.py            Keyphrases by voting over beam hypotheses
├── summary_beams.py             Candidate summaries: 8 beams or 16 samples
├── two_task_scorer.py           Graph network that scores phrases and sentences
├── score_two_task.py            Applies the scorer and selects the keyphrases
├── select_summary.py            Selects the summary
├── evaluate_test.py             Test tables with paired bootstrap
└── config.py, paths.py          Hyper-parameters and file locations

OntoKG/                          Knowledge graph
├── extract_entities.py          Named entities of every article
├── keyphrase_graph.py           Keyphrase statistics, separated into five folds
├── build_candidates.py          Candidate phrases of every article
├── neighbours.py                Similar training articles (TF-IDF)
├── concept_ontology.py          Concept hierarchy induced from the keyphrases
├── build_two_task.py            Phrase and sentence evidence
├── pack_graph.py                One graph per article
├── pack_tokens.py               Token ids and phrase positions of a packed graph
├── hypothesis_nodes.py          Candidate summaries of an article in one file
└── check_two_task.py            Test for label leakage
```

The modules below belong to earlier experiments or to comparison systems. TransMTL++ does not need them as steps, although some of their functions are imported by the files above.

| Modules | Purpose |
|---|---|
| `OntoKG/module1_*.py` to `module9_*.py`, `OntoKG/build_subgraphs.py`, `transmtl/kg_fusion.py`, `transmtl/kg_data.py` | Entity graph linked to Wikidata and fused into TransMTL through gates (`run_pipeline --ontokg`) |
| `OntoKG/ontology.py`, `link_wikidata.py`, `light_selector.py`, `check_leakage.py`, `transmtl/train_scorer.py`, `node_scorer.py`, `score_graph.py` | Scorer for keyphrases only |
| `transmtl/train_plm.py`, `plm_beams.py`, `fast_t5.py` | Multi-task ViT5 as a comparison system |
| `transmtl/hypothesis_reader.py` | Candidate summaries as graph nodes |

## Requirements

| Component | Requirement |
|---|---|
| Operating system | Linux (tested on Ubuntu 24.04) |
| Python | 3.10; package versions are pinned in [`requirements.txt`](requirements.txt) |
| GPU | NVIDIA; TransMTL was trained on an RTX 5090 (32 GB), the graph scorer also on an RTX 2080 Ti (11 GB) |
| NVIDIA driver | Support for CUDA 12.8 or later: run `nvidia-smi` and read `CUDA Version` |
| RAM | Tested with 64 GB |
| Free disk space | About 8 GB for the packages, 12 GB for fastText and 10 GB for the graphs of one seed |
| Tools | `git`, `wget`, [Miniconda](https://docs.conda.io/en/latest/miniconda.html), a C++ compiler (Ubuntu: `sudo apt install build-essential`) |

## Installation

### Code and environment

```bash
git clone https://github.com/ductrunglyn/DTK-2026-TransMTL_v2.git
cd DTK-2026-TransMTL_v2

conda create -n transmtl -c conda-forge --override-channels python=3.10 -y
conda activate transmtl
pip install -r requirements.txt
```

Run every command in this document from the root folder of the repository.

### fastText vectors

The embeddings are initialized with the Vietnamese fastText vectors `cc.vi.300.bin` (4.5 GB to download, 7.2 GB unpacked):

```bash
mkdir -p word_embedding_pretrain
wget -c -P word_embedding_pretrain https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.vi.300.bin.gz
gunzip word_embedding_pretrain/cc.vi.300.bin.gz
```

The result must be the file `word_embedding_pretrain/cc.vi.300.bin`. 

### Data

1. Open [Mendeley Data](https://doi.org/10.17632/4tgx3wm6m3.1) in a browser and download the file `VN-News` (147 MB, a CSV file without extension).
2. Move it into the repository and create the split:

```bash
mkdir -p data
mv ~/Downloads/VN-News data/tintuc_gen_final.csv
sha256sum data/tintuc_gen_final.csv   # b70ce7e8da255a19532347f8e3f42bf436c2e4dd45fb67ab0dcf5dff1fa37a87
python split_dataset.py
```

The split uses a fixed seed (42) and always gives the same training, validation and test sets.

**Using your own data.** Put a CSV file with the columns `title`, `summary`, `content` and `cleaned_keywords` at `data/tintuc_gen_final.csv`, then run `python split_dataset.py`. The column `article_id` is generated when missing and must be unique when present.

### Tokenizer

Build the byte-level BPE vocabulary of 40,000 tokens once, before training:

```bash
TRANSMTL_ALLOW_TOKENIZER_TRAINING=1 python -c "
from transmtl.preprocessing import ensure_tokenizer_for_csv
ensure_tokenizer_for_csv('data/split/trainval.csv', 40000, 2, 'tokenizer')"
```

With the VN-News split, `sha256sum tokenizer/vocab.json` must start with `0fecdc80840514d6`. A checkpoint only works with the tokenizer it was trained with.

### Trial run

To test the installation in less than ten minutes, use 900 random articles. Make the sample, then follow [Data](#data) from the split onwards with `python split_dataset.py --csv data/sample.csv`:

```bash
python -c "
import pandas as pd
pd.read_csv('data/tintuc_gen_final.csv').sample(900, random_state=0).to_csv('data/sample.csv', index=False)"
```

In step 1 of the usage instructions, shorten the training; the other commands stay the same, with `--epochs 2` for the scorer:

```bash
python -m transmtl.run_pipeline --seed 42 \
    --pretrain-args "--epochs 1 --warmup-steps 20" --train-args "--epochs 2 --warmup-steps 20"
```

The scores of a trial run have no meaning. Delete `data/split`, `data/graph`, `tokenizer` and `Results_Score` before the real run.

## Usage instructions

The commands are for seed 42. The experiments use the seeds 42, 41 and 43; repeat steps 1, 2 and 4 to 6 for each of them. Set these variables first, in every new terminal:

```bash
export V3_BF16=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
SEED=42
N=Baseline_seed$SEED
P=Results_Score/du_doan
```

### Step 1. Train TransMTL

```bash
python -m transmtl.run_pipeline --seed $SEED
```

This runs self-pretraining, multi-task training, the choice of the decoding settings on validation, and the scoring of the baseline on the test set. The checkpoint is `Results_Score/Baseline_seed42.pt`.

### Step 2. Generate candidate summaries

```bash
for X in val test; do
    python -m transmtl.summary_beams --name $N --split $X
    python -m transmtl.summary_beams --name $N --split $X --sample 16 --batch 16
done
```

### Step 3. Build OntoKG

Once for all seeds:

```bash
python -m OntoKG.extract_entities
python -m OntoKG.build_candidates --out data/graph/candidates.pkl
python -m OntoKG.neighbours --graph data/graph/candidates.pkl --out data/graph/keyphrase_graph_n5.pkl
python -m OntoKG.build_two_task --graph data/graph/keyphrase_graph_n5.pkl --out data/graph/two_task_n5.pkl

python -m OntoKG.pack_graph --split train \
    --graph data/graph/keyphrase_graph_n5.pkl --two-task data/graph/two_task_n5.pkl
python -m OntoKG.pack_tokens --pack goi_n5_train --encoder base
```

### Step 4. Build the article graphs of one seed

The graphs of the validation and test articles also contain the phrases generated by TransMTL, so they differ between seeds:

```bash
for X in val test; do
    python -m OntoKG.pack_graph --split $X --tag $N --beams $P/${N}_beamtk_K8_$X.pkl \
        --graph data/graph/keyphrase_graph_n5.pkl --two-task data/graph/two_task_n5.pkl
    python -m OntoKG.pack_tokens --pack goi_n5_${X}_$N --encoder base
    python -m OntoKG.hypothesis_nodes --pack goi_n5_${X}_$N --tag gt --split $X \
        --hyps $P/${N}_beamtt_K8_$X.pkl $P/${N}_mautt_K16_$X.pkl
done
```

### Step 5. Train the scorer

```bash
python -m transmtl.two_task_scorer --name $N --pack goi_n5 --epochs 14 --cache cpu --runs full
```

### Step 6. Select keyphrases and summaries

Run validation before test: every threshold and weight is chosen on validation and read back for the test set.

```bash
for X in val test; do
    python -m transmtl.score_two_task --name $N --tag $N --split $X --cache cpu --runs full
    python -m transmtl.select_summary --tag $N --run full --pack goi_n5 --split $X --hyps gt
done
```

### Step 7. Evaluate

```bash
python -m transmtl.evaluate_test --seeds 42            # or: --seeds 42 41 43
```

The tables are printed and written to `Results_Score/evaluation.md` and `Results_Score/evaluation.json`.

### Output files

All predictions are pickle files in `Results_Score/du_doan/`:

| File | Content |
|---|---|
| `<name>_beamtt_K8_<split>.pkl` | 8 candidate summaries per article |
| `<name>_mautt_K16_<split>.pkl` | 16 sampled summaries per article |
| `<name>_beamtk_K8_<split>.pkl` | 8 candidate keyphrase lists per article |
| `<name>_two_full_<split>.pkl` | Phrase and sentence scores, final keyphrases (`pred_kws`) |
| `<name>_two_full_<split>_tt.pkl` | Final summaries (`pred_sum`) |

### Running time

Measured on one RTX 5090 with the full dataset:

| Step | Time |
|---|---|
| Self-pretraining, 40 epochs | about 25 minutes |
| Multi-task training, two runs in parallel on the same GPU | about 4.7 hours |
| Decoding settings and keyphrase voting | about 25 minutes |
| Training of the scorer, 14 epochs | about 10 minutes |

## Reproducing the ablations

**Variants of the scorer.** Train them with the full model, then run step 6 for each name:

```bash
python -m transmtl.two_task_scorer --name $N --pack goi_n5 --epochs 14 --cache cpu \
    --runs full no_onto no_graph no_concept_nodes no_cross no_edges full,no_spans=1 kp_only sum_only

for X in val test; do
    for RUN in no_onto no_graph no_concept_nodes no_cross no_edges full_no_spans1 kp_only sum_only; do
        python -m transmtl.score_two_task --name $N --tag $N --split $X --cache cpu --runs $RUN
        python -m transmtl.select_summary --tag $N --run $RUN --pack goi_n5 --split $X --hyps gt
    done
done
```

| Run | What is removed |
|---|---|
| `no_onto` | Everything that comes from the concept hierarchy |
| `no_graph` | The whole graph; the scorer reads only the text |
| `no_concept_nodes` | Concept nodes |
| `no_cross` | Edges between sentences and phrases |
| `no_edges` | All edges, so there is no message passing |
| `full_no_spans1` | The text around each phrase |
| `kp_only`, `sum_only` | Training on sentences, training on phrases |

**Without sampled summaries.** The summary is chosen among the 8 beams and the sentences of the article:

```bash
for X in val test; do
    python -m transmtl.select_summary --tag $N --run full --pack goi_n5 --split $X --suffix _b8
done
```

**Frequent phrases instead of the ontology.** The concepts are replaced with the same number of frequent phrases:

```bash
python -m OntoKG.build_two_task --concepts frequent \
    --graph data/graph/keyphrase_graph_n5.pkl --out data/graph/two_task_n5freq.pkl
```

Repeat the `pack_*` and `hypothesis_nodes` commands of steps 3 and 4 with `--two-task data/graph/two_task_n5freq.pkl` and the pack name `goi_n5freq`, then steps 5 and 6 with `--pack goi_n5freq`. Add `--suffix _freq` in step 5; the run is then called `full_freq`.

`evaluate_test` adds every ablation whose predictions exist to the tables.

**Check for label leakage.** This rebuilds the graph after the labels of the validation and test articles, or of one training fold, have been destroyed. What the affected articles see must stay identical:

```bash
python -m OntoKG.check_two_task --destroy heldout
python -m OntoKG.check_two_task --destroy fold0
```

## Methodology

```mermaid
flowchart LR
    ART[("News<br/>article")] --> TM["TransMTL<br/>(trained from scratch)"]
    TM --> HS["Candidate<br/>summaries"]
    TM --> HK["Candidate<br/>keyphrases"]
    TR[("Training articles<br/>and keyphrases")] --> ONT["Concept hierarchy,<br/>similar articles"]
    ONT --> G["Graph of<br/>the article"]
    ART --> G
    HK --> G
    G --> SC["GATv2 scorer"]
    SC -- "phrase scores" --> KEY(["Keyphrases"])
    SC -- "phrase and<br/>sentence scores" --> SEL["Summary<br/>selection"]
    HS --> SEL
    SEL --> SUM(["Summary"])

    classDef kg fill:#e8f4ea,stroke:#4b8b5a,color:#1b1b1b
    classDef mtl fill:#e8eefb,stroke:#4a6fb5,color:#1b1b1b
    class TR,ONT,G,SC,SEL kg
    class TM,HS,HK mtl
```

*Green: OntoKG. Blue: TransMTL.*

1. **Split.** The articles are split into training, validation and test sets (60/20/20, seed 42).
2. **TransMTL.** A shared encoder with an MMoE layer feeds a summary decoder and a keyphrase decoder, both with copying. The model is first pretrained on the training articles by generating masked sentences, then trained on both tasks with PCGrad. The word embeddings are initialized with fastText.
3. **Ontology.** The concept hierarchy is induced from the training keyphrases: a phrase that begins several longer keyphrases becomes their parent, as in `giá` ⊃ `giá vàng` ⊃ `giá vàng SJC`. No external knowledge base is used.
4. **Graph of an article.** The nodes are candidate phrases, sentences, concepts and 30 similar training articles. The edges are typed and weighted.
5. **No label leakage.** The training set is divided into five folds. A training article only sees statistics from the four folds that do not contain it. Validation and test articles see the whole training set, and their own labels are never read.
6. **Scorer.** Three GATv2 layers on top of the encoder of TransMTL give one score for each phrase and each sentence. Both tasks are learned by the same network.
7. **Selection.** The keyphrases combine the scores with the votes of the 8 candidate lists. The summary is chosen by a linear score among the generated summaries and the five best sentences of the article, so it can be a sentence of the article.
8. **Evaluation.** ROUGE is computed on syllables. Keyphrases are normalized to Unicode NFC and matched exactly; micro F1 is also reported for phrases that are present or absent in the article, and seen or unseen in training. Combined is the mean of ROUGE-L and F1. Systems are compared with a paired bootstrap over articles (2,000 resamples) for each of the three seeds.

## Configuration

The locations used by TransMTL can be changed with environment variables; the full list is in [`transmtl/paths.py`](transmtl/paths.py). The graph steps always read `data/split` and `data/graph`, so keep the default data folder when you use OntoKG.

| Environment variable | Default | Meaning |
|---|---|---|
| `TRANSMTL_FASTTEXT` | `word_embedding_pretrain/cc.vi.300.bin` | fastText vectors |
| `TRANSMTL_TOKENIZER_DIR` | `tokenizer` | BPE vocabulary |
| `TRANSMTL_RUNS_DIR` | `Results_Score` | Checkpoints, predictions and results |
| `V3_BF16` | `0` | `1` trains in BF16, as in the experiments |

The hyper-parameters of TransMTL are in [`transmtl/config.py`](transmtl/config.py), those of the scorer are options of `python -m transmtl.two_task_scorer --help`.

## Troubleshooting

| Problem | Solution |
|---|---|
| `fasttext` fails to compile | Install a C++ compiler: `sudo apt install build-essential` |
| `The NVIDIA driver on your system is too old` | Update the driver, or install `torch==2.8.0` for an earlier CUDA version as described in the [PyTorch instructions](https://pytorch.org/get-started/previous-versions/) |
| `No tokenizer in ...` | Build the [tokenizer](#tokenizer) |
| `step '...' failed` | Read the log file named in the message |
| `CUDA out of memory` in step 1 | Reduce `BATCH_SIZE` in `transmtl/config.py` |
| `CUDA out of memory` in steps 2, 5 or 6 | Use a smaller `--batch` in steps 2 and 5, and `--cache cpu` in steps 5 and 6 |
| Step 2 was interrupted | Run the same command again; it continues from the last saved part |

## Citation

The paper has not been published yet. Until then, please cite the manuscript and this repository:

```bibtex
@unpublished{dinh2026transmtlontokg,
  title  = {{TransMTL++}: a multi-task model with an ontology-grounded knowledge graph for joint
            {Vietnamese} news summarization and keyphrase extraction},
  author = {Dinh, Thu Khanh and Hoang, Duc Trung and Vu, Duc Thi and Le, Hoang Son},
  year   = {2026},
  note   = {Manuscript. Code: https://github.com/ductrunglyn/DTK-2026-TransMTL_v2}
}
```

Dataset:

```bibtex
@misc{hoang2026vnnews,
  title     = {VN-News: A Vietnamese News Dataset for Text Summarization and Keyword Extraction},
  author    = {Hoang, Duc Trung},
  year      = {2026},
  publisher = {Mendeley Data},
  version   = {1},
  doi       = {10.17632/4tgx3wm6m3.1}
}
```

This work uses [fastText](https://fasttext.cc/docs/en/crawl-vectors.html), [underthesea](https://github.com/undertheseanlp/underthesea) and the [Electra NER model of NlpHUST](https://huggingface.co/NlpHUST/ner-vietnamese-electra-base). Please also follow their licenses and cite them when you use them.

## License and contributing

- **Code.** No license has been chosen yet. Until a `LICENSE` file is added, all rights are reserved by the authors; please contact them before reusing the code.
- **Data.** CC BY 4.0, see the terms of use in [Dataset information](#dataset-information).
- **Contributing.** Report problems and suggestions in the [issue tracker](https://github.com/ductrunglyn/DTK-2026-TransMTL_v2/issues). For a pull request, describe the change, keep code and comments in English, and run the [trial run](#trial-run) before submitting.
