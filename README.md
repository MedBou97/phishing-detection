# Multi-Agent Phishing Website Detection

This BLM3120 Information Retrieval and Web Search term project compares three
supervised learning algorithms for classifying websites as phishing or
legitimate. It measures how the models perform under the same conditions and
how training set size, model parameters, and outlier exclusion affect the results.

## Dataset

The [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
is available from the UCI Machine Learning Repository. The CSV contains
235,795 records and 54 features derived from URLs and webpages. It includes
134,850 legitimate records and 100,945 phishing records. UCI encodes phishing
as label `0`, which the project treats as the positive class.

Download the CSV from UCI and place it in `data/raw/` when preparing the local
dataset. The workflow will keep the source file immutable.

## Workflow

A main Hugging Face smolagents agent turns a natural-language request into a
plan, asks the user to approve it, and delegates one task at a time. Six task
agents handle data transformation, filtering, feature extraction, outlier
detection, algorithm execution, and evaluation. Each agent consults the LLM.
Python tools perform the computations. The workflow asks for explicit approval
before excluding detected outliers from the training data.

The project compares **Gaussian Naive Bayes**, **Decision Tree**, and
**Linear SVM** on a shared holdout. Preprocessing and outlier detection are
fitted on training data. Experiments measure accuracy, precision, recall,
F1-score, algorithm runtime and memory usage, per-agent execution time, and
per-agent LLM call counts and durations.

## Planned interface and stack

| Screen | Purpose |
| --- | --- |
| Dataset Manager | Explore dataset summaries, feature distributions, and filtered samples. |
| Workflow Runner & Agent Monitor | Submit instructions, approve plans and outlier exclusions, and follow agent progress and reports in real time. |
| Results & Analysis | Compare metrics, review example predictions, and export results and plots. |

The planned backend uses Python, FastAPI, Pandas, NumPy, scikit-learn, and
smolagents with Gemini as the initial LLM provider. The frontend uses React,
TypeScript, Vite, Tailwind CSS, and Recharts. Server-Sent Events carry progress
updates, and the local filesystem stores datasets and run artifacts.

## Project status

The architecture is approved and initial backend setup files are in place.
The agent prototype and application are pending. See the
[approved architecture](docs/architecture.md), [project proposal](docs/project-proposal.md),
and [course requirements](docs/project-requirements.md) for details.
