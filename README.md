# APE-Prop: Interactive Correction Propagation for Document-Level Machine Translation Post-Editing

APE-Prop (Automatic Post-Editing Propagation) investigates how corrections made by professional translators can be reused in subsequent segments of a document. Its aim is to reduce repetitive post-editing effort and support terminological consistency while keeping translators in control of suggested changes.

This repository contains the experimental pipeline and accompanying data used to evaluate correction propagation on **APEX-VW**, a document-level English–Spanish post-editing corpus in the healthcare domain. The interactive Gradio demonstration is hosted separately.

- **Interactive demo:** [APE-Prop on Hugging Face Spaces](https://huggingface.co/spaces/tharindu/APE-Prop_Demo)
- **Dataset:** [APEX-VW on Zenodo](https://zenodo.org/records/20457388)

## Repository contents

| File | Description |
| --- | --- |
| `apex_prop.py` | Experimental pipeline, propagation engines and evaluation metrics. |
| `apex_vw_src_mt_pe.csv` | Aligned English source, Spanish machine translation and professional post-edits. |
| `apex_vw_termbase.csv` | Consolidated terminology resource containing 215 entries. |
| `apex_vw_acronyms.csv` | Consolidated acronym resource containing 79 entries. |
| `run_apex_prop.sh` | Example SLURM script for running experiments on an HPC cluster. |

## Dataset

APEX-VW comprises seven NHS virtual-ward and related healthcare documents, approximately 42,000 English words and 2,712 aligned segments. Each segment contains an English source, raw Spanish machine translation and professional Spanish post-edit produced in Trados Studio. The machine translations were generated using DeepL, ModernMT, Language Weaver and an OpenAI GPT-5-based system.

The corpus preserves document identity and segment order, enabling experiments that reuse earlier post-editing decisions in later contexts.

## Installation

Use Python 3 in a virtual environment. The deterministic engines require no model downloads or API access.

```bash
python -m venv .venv
source .venv/bin/activate
pip install sacrebleu
```

For local Hugging Face language models, install the optional dependencies:

```bash
pip install torch transformers accelerate
```

For OpenAI-compatible inference endpoints or optional COMET evaluation:

```bash
pip install openai unbabel-comet
```

Local LLM inference may require a GPU with sufficient memory. Gated models require appropriate Hugging Face access and authentication.

## Propagation engines

| Engine | Description |
| --- | --- |
| `raw_mt` | Unmodified machine translation baseline. |
| `human_pe` | Professional post-edit reference (oracle; not a deployable engine). |
| `fuzzy_tm` | Translation-memory-style reuse of earlier post-edits based on source similarity. |
| `indicative_tb` | Constrained terminology replacement using an indicative starting term base. |
| `edit_memory` | Deterministic propagation of recurring MT-to-PE substitution patterns. |
| `llm_rules` | LLM-induced correction rules, applied deterministically or by an LLM. |
| `rag_llm` | In-context post-editing using retrieved examples from the observed prefix. |
| `hybrid` | Deterministic edit-memory proposals validated or refined by an LLM. |

The fuzzy-TM engine uses a token-level Jaccard prefilter of 0.40 and a default SequenceMatcher similarity threshold of 0.80. The edit-memory engine requires a minimum support of two occurrences and a consistency threshold of 75%.

## Running experiments

Run the following commands from the repository root.

### Deterministic baselines

```bash
python apex_prop.py \
  --engines raw_mt fuzzy_tm edit_memory \
  --prefixes 0.25 0.5 0.75 \
  --out results_deterministic.json
```

### Indicative term-base baseline

To reproduce this baseline without using final terminology decisions, provide a separate CSV containing the terminology genuinely available before post-editing:

```bash
python apex_prop.py \
  --engines raw_mt indicative_tb \
  --indicative_tb indicative_starting_tb.csv \
  --prefixes 0.25 0.5 0.75 \
  --out results_termbase.json
```

**Important:** The original starting term-base CSV is not included in this archive. If no valid `--indicative_tb` file is supplied, the pipeline uses the first 21 entries of the consolidated term base as a retrospective stand-in and issues a warning. This fallback must not be treated as an independently obtained pre-editing resource; it may introduce information leakage. Exclude the indicative term-base baseline or explicitly report the proxy when the original starting resource is unavailable.

### LLM-induced rules

```bash
python apex_prop.py \
  --engines raw_mt llm_rules \
  --llm_backend hf \
  --llm_model Qwen/Qwen2.5-7B-Instruct \
  --apply_mode det \
  --prefixes 0.25 0.5 0.75 \
  --out results_llm_rules.json
```

Use `--apply_mode llm` instead of `det` to have the LLM also apply the induced rules to the translation segments.

### Retrieval-based and hybrid approaches

```bash
python apex_prop.py \
  --engines raw_mt edit_memory rag_llm hybrid \
  --llm_backend hf \
  --llm_model Qwen/Qwen2.5-7B-Instruct \
  --prefixes 0.5 \
  --out results_rag_hybrid.json
```

The `--llm_model` argument can be changed to another compatible instruction-tuned model. The default decoding temperature is zero. To inspect all available command-line options, run:

```bash
python apex_prop.py --help
```

For HPC execution, adapt the partition, GPU requirements, environment, paths and SLURM settings in `run_apex_prop.sh` to your cluster before submission. In the original script, correct the assignment `SCRIPT= apex_prop.py` to `SCRIPT=apex_prop.py` and make sure all data paths resolve from the working directory.

## Evaluation protocol

For each document, the pipeline divides the ordered segments into an observed prefix and a held-out suffix. Propagation engines learn from the source–MT–PE triplets in the prefix and generate suggestions for later segments. The default prefix fractions are 25%, 50% and 75%. The suffix post-edits are reserved for evaluation rather than provided to the engines.

The consolidated term base and acronym list are used to assess terminological consistency, with the explicit exception of the indicative-term-base fallback described above.

Evaluation includes:

- **Translation quality:** TER, BLEU and chrF; optional COMET.
- **Propagation precision:** proportion of changed segments whose TER improves relative to raw MT.
- **Harm rate:** proportion of all evaluated segments whose TER worsens after propagation.
- **Coverage:** estimated recovery of applicable repeated correction patterns.
- **Terminological consistency:** comparison with the consolidated terminology and acronym resources.

The pipeline reports results in JSON and includes paired bootstrap comparisons against the raw MT baseline. The experimental metrics use professional post-edits as references and are not a substitute for a user study or clinical-quality assessment.

## Interactive demonstration

The separately hosted Gradio demo illustrates edit-memory propagation within an interactive post-editing workflow. Users can revise MT outputs, inspect proposed correction rules, accept or reject suggestions and commit edits for reuse in later segments. The demonstration is intended to complement the offline experiments; it is not a Trados Studio plugin.

## Licence

The APEX-VW dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** licence. Please refer to the [Zenodo record](https://zenodo.org/records/20457388) for dataset attribution and licence information.

The experimental software and interactive demonstration are separate from the dataset for licensing purposes. The dataset licence does not automatically apply to the software. Consult the code repository for software reuse terms.

## Citation

If you use the dataset, please cite the original APEX-VW publication (Escribe et al., 2026) and the dataset's Zenodo record. Please also cite the accompanying APE-Prop paper when using the propagation methods or experimental pipeline, once its bibliographic details become available.
