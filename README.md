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

## Run the Task 1 prototype

Use the repository root for these commands. For a fresh setup, create
the virtual environment and install the dependencies.

```bash
python3 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
```

Copy `.env.example` to `backend/.env` if it does not already exist, then set
`GEMINI_API_KEY` there. Keep the existing environment if it is already set up.
Environment variables take precedence over `backend/.env`, with a root
`.env` as a fallback. Check your project's active model quota in
[Google AI Studio](https://aistudio.google.com/rate-limit).

```bash
# Display the demo plan.
backend/.venv/bin/python -m backend.prototype

# Approve the plan and run the live Gemini demo.
backend/.venv/bin/python -m backend.prototype --approve

# Run the offline tests with scripted model responses.
backend/.venv/bin/python -m unittest discover -s tests -v
```

The demo should finish with `Main agent result: 3, 2`. Its printed audit path
points to a JSONL file in `results/prototype/` containing agent identities,
model messages, tool schemas, responses or failure metadata, and call
durations. API key headers are outside the audit log.

The CLI and approval flag are in `backend/prototype.py`. The two agents and
delegation checks are in `backend/agents/prototype.py`. The provider adapter
and audit logging are in `backend/models/prototype_model.py`. The standalone
word-count function is in `backend/tools/prototype_tools.py`.

## Project status

Task 1 verifies sequential delegation and model-call logging with two agents
and synthetic text. The dataset workflow, remaining agents, and web
application are planned. See the [approved architecture](docs/architecture.md),
[project proposal](docs/project-proposal.md), and
[course requirements](docs/project-requirements.md) for details.
