# polymer-wvtr-agent

Machine-learning model, closed-loop experiment selection and LLM-agent tools for the
**water vapour transmission rate (WVTR)** of polymers, aimed at moisture barriers such as
the encapsulation of perovskite solar cells.

- **Data:** 463 curated measurements (264 formulations, 86 polymer families), thickness-normalised
  WVTR in g mm m⁻² day⁻¹ with test temperature and relative humidity; extracted values carry their source, and
  257 rows come from the author's own literature curation (see data/SOURCES.md).
- **Model:** RDKit descriptors of the repeat units (weight-averaged for blends and copolymers)
  plus test conditions → XGBoost; a bootstrap ensemble gives an uncertainty, Tanimoto similarity
  to the training set gives an applicability-domain check.
- **Closed loop:** a simulated self-driving-lab campaign compares random, greedy and
  Bayesian-optimisation (lower confidence bound) experiment selection.
- **Agent:** eight tools (list and rank common polymers by name, predict, explain, search,
  screen 10,000 PI1M polymers, suggest next experiments, add a measurement and retrain) exposed
  through function calling to Claude, OpenAI models or a local model via Ollama. Polymers can be
  given by name (`{"name": "PVDC"}`), so small local models need not write SMILES; invalid
  inputs return error messages with examples so the model can correct itself.

![benchmark](results/benchmark.png)

## Results (`python run_benchmark.py`)

5-fold cross-validation, 3 repeats, target = log10 WVTR:

| split | what it tests | R² | MAE (log10) |
|---|---|---|---|
| grouped by formulation | a new grade or composition of polymer families already in the data | 0.70 | 0.43 (≈ factor 2.7) |
| grouped by polymer family | a chemistry the model has never seen | 0.44 | 0.60 (≈ factor 4) |

The family split is the honest number for screening new chemistries. Random (ungrouped) splits
give higher R² because repeated measurements of the same polymer leak between train and test;
they are not reported here.

Closed loop (125 formulations measured at 35–41 °C and 85–100 % RH, 5 random starting
measurements, 30 further experiments, 20 repeats): after 30 experiments the best barrier found
has mean log10 WVTR −1.88 (random), −2.12 (greedy) and −2.24 (lower confidence bound), against
−2.52 for the best formulation available. Uncertainty-aware selection keeps improving where
greedy selection stalls; it is not faster at finding the first top-5 % candidate (medians 11
vs 5 experiments for greedy and 8.5 for random).

Panel a of the figure uses the 10-model ensemble (R² = 0.39 under the family split); the table
uses single models.

## What the model can and cannot do

- Predictions come with an uncertainty (ensemble SD) and a similarity to the nearest training
  polymer. The SD does **not** grow for unfamiliar chemistry; the similarity does. Treat
  predictions marked "OUTSIDE training domain" as hypotheses.
- Screening PI1M: most of the top predicted candidates are outside the training domain, so
  the list is a starting point for experiments, not a ranking to trust.
- Additives, crystallinity, orientation and fillers are not encoded; they explain part of the
  remaining error.
- Some sources disagree strongly for the same polymer (for example butyl rubber near room
  temperature differs by more than a factor of 10 between two handbooks), which limits accuracy
  for those families. Polyisobutylene is predicted as a mediocre barrier although it is known
  to be among the best; treat this as a known failure.
- Small local models (3B parameters) often call tools with wrong arguments; 7B+ local models or
  hosted models give much better agent answers.

## Quick start

```bash
pip install -r requirements.txt
python run_benchmark.py                 # cross-validation, closed loop, figure (~6 min on 2 cores)
python agent.py --provider none         # scripted tool calls, no LLM needed
```

With an LLM (keys only from environment variables):

```bash
export ANTHROPIC_API_KEY=...  && pip install anthropic && python agent.py --provider anthropic
export OPENAI_API_KEY=...     && pip install openai    && python agent.py --provider openai
ollama pull qwen2.5:7b        && pip install openai    && python agent.py --provider ollama
```

Ask your own question with `--question "..."`. Every tool call and result is written to
`agent_log.json`.

**Answer check.** The LLM's answer is checked by code before it is shown:

- every number in the answer must appear in a tool output (otherwise it is listed as unverified);
- the answer must include the warnings, must not call the predictions reliable, and must not quote
  internal field names.

If the check finds problems, the model gets one request to correct them, and the answer with fewer
problems is kept. Below the LLM's answer, `agent.py` also prints the tool's own summary, written by
code rather than by the LLM, so the key numbers are always available unaltered. Everything (first
answer, correction, check results) is saved in `agent_log.json`. On a test run with a 3B local
model the number check flagged all nine likely-range values the model had invented. It catches
invented numbers, not real numbers attached to the wrong polymer. LLM calls use temperature 0.

**Example run.** [`results/example_agent_log_qwen2.5-3b.json`](results/example_agent_log_qwen2.5-3b.json) is a complete log from a laptop (GTX 950M, 4 GB) running qwen2.5:3b through Ollama in about 4 minutes: every number in the answer was found in the tool output and no correction round was needed.

With small local models, give Ollama a larger context window if answers look cut off or confused:
set the environment variable `OLLAMA_CONTEXT_LENGTH=8192` before starting Ollama.

Using the tools from Python:

```python
from wvtr.tools import PolymerLab
lab = PolymerLab()
lab.predict_wvtr([{"smiles": "*CC*", "weight": 0.7}, {"smiles": "*CC(*)OC(C)=O", "weight": 0.3}],
                 temperature_C=38, relative_humidity=90)
```

## Repository layout

```
data/wvtr_dataset.csv     curated measurements (see data/SOURCES.md)
data/pi1m_pool.csv        10,000 PI1M polymers with SA scores, for screening
wvtr/data.py              loading, formulation and polymer-family keys
wvtr/features.py          descriptors, condition features, fingerprints
wvtr/model.py             XGBoost, bootstrap ensemble, grouped folds
wvtr/library.py           common polymers by name (PE, PIB, PVDC, EVA, ETFE, ...)
wvtr/tools.py             agent tools and their function-calling schemas
agent.py                  LLM agent loop (Anthropic, OpenAI, Ollama, or scripted)
run_benchmark.py          cross-validation, closed-loop simulation, figure
results/                  metrics.json and benchmark.png from the last run
```

## Data and citation

Measurement values are compiled from handbooks, papers, patents and datasheets listed in
[data/SOURCES.md](data/SOURCES.md); please cite the original sources when you use them.
Code: MIT license.

Author: Mahmoud Samadpour · [Google Scholar](https://scholar.google.com/citations?user=AvYtOt0AAAAJ) · [GitHub](https://github.com/samadpour)
