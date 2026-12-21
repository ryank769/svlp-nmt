# Semantic-Aware Vocabulary Pruning for Neural Machine Translation

> Can Locality Sensitive Hashing reduce the NMT output vocabulary without destroying translation quality?

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch)](https://pytorch.org/) [![Hugging Face](https://img.shields.io/badge/Transformers-Hugging%20Face-yellow?logo=huggingface)](https://huggingface.co/docs/transformers)

A research/course project exploring semantic-aware candidate-vocabulary selection for neural machine translation.

---

## Results at a glance

This project evaluates vocabulary-pruning strategies for **Helsinki-NLP/opus-mt-en-de** on the English-to-German WMT14 test set. The full decoder scores a vocabulary of 58,101 tokens; pruning methods restrict the output layer to a smaller candidate set per sentence.

**Main finding: a smaller output vocabulary does not automatically produce faster end-to-end translation.** Candidate construction can cost more than it saves, while aggressive pruning can sharply reduce translation quality.

| Configuration | Avg. candidate vocabulary | BLEU | chrF | COMET | Throughput vs. full |
|---|---:|---:|---:|---:|---:|
| Full vocabulary | 58,101 | **27.27** | **58.41** | **0.8422** | 1.00× |
| Lexicon (10) + freq-2000 | 2,112 | 22.80 | 54.48 | **0.7882** | 0.91× |
| LSH-expand (5 seeds, 10 neighbours) + freq-2000 | 2,603 | 22.29 | 53.94 | 0.7846 | 0.78× |
| LSH-expand (5 seeds, 10 neighbours) + freq-500 | 1,141 | 19.87 | 51.45 | 0.7316 | 0.88× |
| Exact-expand (5 seeds, 10 neighbours) + freq-500 | 1,065 | 20.79 | 52.02 | 0.7387 | 0.74× |
| Frequency-1000 | 1,002 | 5.47 | 25.74 | 0.3870 | 0.60× |

Throughput is measured sentences/second divided by the full-vocabulary baseline. Values below 1.00× mean slower end-to-end execution. COMET is higher-is-better. These values come from the recorded GPU experiment CSVs; they are not claims of speedup.

### BLEU / vocabulary / throughput trade-off

![BLEU quality versus candidate vocabulary size and throughput](results/tradeoff_en-de_cuda.svg)

### COMET trade-off

![COMET quality trade-off plot](results/tradeoff_comet_en-de_cuda.svg)

---

## What was tested

1. **Full decoding** — reference system scoring the entire target vocabulary.
2. **Frequency pruning** — retain the most frequent target tokens for every sentence.
3. **Lexicon + frequency** — combine frequent target tokens with dictionary candidates derived from source words.
4. **LSH-direct** — retrieve target embedding neighbours using source-word embeddings.
5. **LSH-expand** — use dictionary translations as semantic seeds, then add their target-embedding neighbours.
6. **Exact-expand** — exact nearest-neighbour search instead of LSH, for retrieval and cost comparison.

The central proposal is **LSH-expand**: dictionary candidates provide translation-oriented seeds, while embedding neighbours can add related forms and alternatives.

## What the results tell us

### 1. Lexicon candidates preserve more quality than frequency-only pruning

On this run, `freq-1000` achieves only **5.47 BLEU** and **0.387 COMET**, with 61.5% coverage of the full model's output tokens. In contrast, `lex(10)+freq500` reaches **20.23 BLEU**, **0.727 COMET**, and 86.2% coverage with an average candidate set of about 633 tokens. Candidate relevance matters more than simply keeping a fixed number of frequent words.

### 2. LSH expansion is competitive in quality, but not faster end-to-end here

`lsh-expand(s=5,m=10)+freq2000` reaches **22.29 BLEU** and **0.7846 COMET**, close to `lex(10)+freq2000` at **22.80 BLEU** and **0.7882 COMET**. However, measured throughput is **0.78×** the full decoder, versus **0.91×** for the lexicon baseline. The candidate-generation cost prevents an end-to-end gain in this setup.

### 3. LSH retrieval was slower than exact kNN in the measured vocabulary regime

The included `lsh_benchmark.csv` records exact top-20 search at about **0.875 ms/query**. Tested LSH settings range from about **1.53 to 5.90 ms/query**, with recall@20 from **0.274 to 0.676**. For this approximately 58k-token vocabulary, exact search is both faster and more accurate in these measurements. LSH may become more attractive at substantially larger vocabulary sizes, but that requires a separate benchmark.

### 4. The direct embedding baseline is a negative result

`lsh-direct(m=20)+freq500` reaches **4.78 BLEU** and **0.316 COMET**. This supports seeding expansion with dictionary translations rather than assuming raw source-word embedding neighbours are good target-side translation candidates.

### 5. Output-layer savings do not guarantee overall speedups

The model is relatively small. Decoder overhead, candidate construction, and other operations remain part of total runtime. The output-layer benchmark helps show the computational opportunity, but it is not the same as end-to-end translation throughput.

---

## Improvement plan

| Priority | Improvement | Why it matters | Evaluation |
|---|---|---|---|
| **P0** | Make candidate generation cheaper | LSH retrieval currently costs more per query than exact kNN in this vocabulary regime. | Profile pruning time and get below 0.875 ms/query before claiming an advantage here. |
| **P0** | Cache reusable candidate sets / neighbour lookups | Repeated source tokens and seeds can trigger redundant retrieval. | Measure cache hit rate, memory use, and total pruning time. |
| **P1** | Tune LSH tables, bits, and probes | More probes improve recall but increase latency. | Plot recall@k against ms/query and compare Pareto-optimal settings. |
| **P1** | Improve dictionary quality | The current lexicon uses a 100k-pair sample with sentence-level co-occurrence / Dice scoring. | Compare larger samples and a word-aligner-derived lexicon; report BLEU, chrF, COMET, and coverage. |
| **P1** | Tune candidate budget dynamically | A fixed `k_base` can be wasteful for easy sentences and restrictive for difficult ones. | Test source-length / uncertainty-aware budgets at matched average vocabulary sizes. |
| **P2** | Evaluate larger vocabularies and another language pair | LSH's intended advantage may emerge only at larger vocabulary scales. | Add en-fr and a larger-vocabulary model with controlled data and timing. |
| **P2** | Profile GPU and CPU separately with repeated runs | Small timing differences are noisy and hardware-dependent. | Report warm-up, repetitions, mean/std, hardware, and batch size. |

**Success criterion:** improve end-to-end throughput at a comparable quality level—not merely reduce the number of logits computed. Include candidate-generation and preprocessing time in every speed claim.

## Method and implementation

The experiment uses the pretrained **Helsinki-NLP/opus-mt-en-de** MarianMT model. The output vocabulary in the recorded run has 58,101 tokens. Candidate pruning is applied to the output projection so logits are computed only for selected target IDs.

The LSH implementation uses SimHash-style random hyperplanes, multiple hash tables, and optional multi-probe lookup. Exact kNN is retained as a retrieval baseline. The lexicon baseline is learned from parallel training pairs using token co-occurrence and Dice scoring.

### Repository structure

```text
svlp-nmt/
├── data.py                  # Dataset loading
├── lexicon.py               # Co-occurrence / Dice lexicon construction
├── lsh.py                   # SimHash LSH and exact kNN retrieval
├── pruning.py               # Full, frequency, lexicon, and LSH pruners
├── decoding.py              # Pruned output head and translation loop
├── run_experiments.py       # Experiment runner, metrics, and plots
├── comet_eval.py            # COMET evaluation
├── requirements.txt
├── results/
│   ├── main_results_en-de_cuda.csv
│   ├── comet_en-de_cuda.csv
│   ├── lsh_benchmark.csv
│   ├── layer_benchmark.csv
│   ├── tradeoff_en-de_cuda.png
│   └── tradeoff_comet_en-de_cuda.png
└── .gitignore
```

Generated hypothesis JSON, COMET caches, and large serialized lexicons are excluded from Git because they can be regenerated and are not required to inspect the aggregate results.

## Reproduce the experiment

The workflow is designed for Google Colab or Kaggle with a GPU. From the project directory:

```bash
pip install -r requirements.txt
pip install --no-deps unbabel-comet==2.2.7

# Small smoke test
python run_experiments.py --quick --comet

# Main English-to-German run
python run_experiments.py --n_test 500 --comet
```

To run decoding on CPU:

```bash
python run_experiments.py --device cpu --n_test 200 --comet
```

To evaluate without translating again, use a saved hypotheses file:

```bash
python comet_eval.py results/hyps_en-de_cuda.json
```

The model and dataset are downloaded by the Hugging Face / datasets stack when the script runs. COMET evaluation requires additional dependencies and model downloads.

## Metrics

- **BLEU** and **chrF** — corpus-level translation quality.
- **COMET** — learned neural evaluation metric; higher is better.
- **Average vocabulary** — mean number of candidates scored per sentence.
- **Coverage of full output** — fraction of the full system's output token IDs found in the candidate set; diagnostic only.
- **Sentences/second and speedup** — end-to-end translation throughput and its ratio to the full baseline.
- **LSH recall@20 and query time** — retrieval quality and latency against exact kNN.

## Limitations and interpretation

- The reported comparisons are from one recorded GPU experiment output. Hardware, batch size, warm-up, and implementation details affect timing; repeat runs before broad performance claims.
- The lexicon is learned from a 100k-pair WMT14 training sample and uses sentence-level co-occurrence rather than a dedicated word aligner. Domain mismatch with the news test set may affect candidate quality.
- LSH does not outperform exact kNN in the included 58k-vocabulary microbenchmark. Larger vocabularies need to be tested rather than assumed to benefit.
- Candidate pruning changes which tokens the decoder can produce and can reduce output quality. The full model remains the quality reference.
- The GPU throughput numbers show that pruning can be slower overall. This is an important experimental result, not evidence of speedup.

## References

- [Helsinki-NLP/OPUS-MT English-German model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de)
- [WMT14 translation task](https://www.statmt.org/wmt14/)
- [Unbabel COMET](https://github.com/Unbabel/COMET)
- [SacreBLEU](https://github.com/mjpost/sacrebleu)

---

**Research question:** can semantic candidate selection make NMT decoding both cheaper and useful at realistic quality levels?
