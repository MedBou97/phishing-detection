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

## Inspect the dataset and create the holdout

With the PhiUSIIL CSV in `data/raw/` and the backend dependencies installed,
run from the repository root.

```bash
backend/.venv/bin/python -m backend.dataset
backend/.venv/bin/python -m unittest discover -s tests -v
```

The command writes `inspection.json` and `split.csv` under
`data/runs/phiusiil-seed-42/`. The report records the source SHA-256, schema
and class counts, filtering counts, feature policy, and split settings.
`split.csv` stores the zero-based source record index after the header and its
partition. Use it with the matching source fingerprint. To reproduce the run
in a new directory, pass `--output data/runs/phiusiil-repeat`.

The tool filters rows with invalid labels, unusable URLs, or malformed
numeric training features. Blank numeric values are counted for later
training-only imputation. It excludes conflicting labels for the same valid
URL and keeps the first valid row for each remaining duplicate URL. These
decisions affect the split manifest. The source CSV is read-only.

The holdout uses the first fold of a seeded, stratified five-fold split
grouped by parsed hostname. Hostname grouping folds case, a trailing dot,
and the `www.` prefix. This keeps rows sharing that hostname together,
including HTTP and HTTPS variants. Different subdomains may still appear
in different partitions. Preserve the saved holdout across experiments.

### Feature eligibility

The starting allowlist contains 44 numeric fields describing the individual
URL or page. The source label is the target. Filename, URL, domain, TLD, and
title are excluded from the model inputs. The URL provides hostname groups.

- `TLDLegitimateProb` explicitly represents legitimacy. `URLSimilarityIndex`
  and `URLCharProb` are withheld until their reference data and any
  corpus-level statistics can be shown to be independent of the holdout.
- `CharContinuationRate`, `DomainTitleMatchScore`, and `URLTitleMatchScore`
  are also withheld from this conservative baseline pending a derivation
  audit. Their exclusion reflects uncertainty about feature provenance.

UCI describes the dataset and identifies several supplied derived fields.
[UCI PhiUSIIL feature documentation](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)

## Prepare features and propose outliers

```bash
backend/.venv/bin/python -m backend.preprocessing
backend/.venv/bin/python -m unittest discover -s tests -v
```

The command verifies the CSV fingerprint against the saved split. It fits
median imputation and standard scaling on training rows and uses those same
parameters to transform the holdout. A seeded Isolation Forest then proposes
training outliers at a default contamination of 1%. This is a review threshold.
An unusual row can still be a valid example, so review counts by class before
approving any exclusion.

Artifacts are saved under `data/runs/phiusiil-prepared/`. The `features.npz`
arrays contain both complete partitions, their labels, and source row IDs.
`outlier_proposal.csv` contains one proposal flag per training row.
`preparation.json` records the method, parameters, source and split
fingerprints, and proposed counts by class. The proposal only records flags.
Applying it requires explicit approval in the future workflow.

Use `--output` to choose a new output directory and `--contamination` to
change the proposal threshold. For training-size experiments, refit the same
preprocessing and detector on each training subset and reuse the fixed
holdout row IDs.

## Train and compare the three classifiers

```bash
backend/.venv/bin/python -m backend.model_comparison
backend/.venv/bin/python -m unittest discover -s tests -v
```

The baseline fits Gaussian Naive Bayes, a Decision Tree, and Linear SVM on all
prepared training rows. Each model predicts the same holdout. The evaluation
uses phishing (label `0`) as the positive class. Confusion matrices are ordered
legitimate, then phishing, for both actual rows and predicted columns.

The command saves `metrics.csv`, `predictions.csv`, and `comparison.json` in
`data/runs/phiusiil-baseline/`. Use `--output` to save a repeat separately.
Runtime measures fit plus prediction. Peak RSS is measured in a fresh
per-model process on Linux or macOS and includes Python, loaded data, and
the model. Linux uses the worker's memory high-water mark when available. Training size, parameter sweeps, and outlier comparisons are
separate experiments.

## Run the seven-agent workflow

```bash
backend/.venv/bin/python -m backend.run_workflow \
  'Compare all three models on 10 percent of training and ask before excluding outliers.'
```

The main agent presents a plan with the training percentage, model parameters
and outlier policy. Type `yes` to approve it. If it proposes outlier exclusion,
the run pauses for a separate decision. Declining exclusion keeps every selected
training row. Enter a follow-up such as `Set the Decision Tree maximum depth
to 4` after a completed run. It asks for fresh approval and can reuse the
prepared features when the source and training percentage match.

Each run writes `workflow.json`, `events.jsonl`, `llm.jsonl`, and the available
stage artifacts to a new directory under `data/runs/`. The event log records
delegations, timings, reports, explicit reviews, and approval decisions.
The Gemini rate defaults to 12 requests per minute across the seven agents.
Override it with `LLM_REQUESTS_PER_MINUTE` based on your project's quota.
Logged model-call wall times include provider pacing. Keep the CLI open while
it waits for input. Saved reports and events are readable after the CLI exits.

## Start the local API

```bash
backend/.venv/bin/python -m pip install -r backend/requirements.txt
backend/.venv/bin/python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

After signing in, open the interactive API docs on the same origin. Use one server
process. A background worker serializes workflow operations while the
server continues to serve dataset views, status, and events.

| Request | Purpose |
| --- | --- |
| `GET /api/dataset` | Dataset counts and feature names |
| `GET /api/dataset/samples?label=0&limit=20` | Filtered, paginated row previews |
| `GET /api/dataset/distribution?feature=URLLength` | Numeric histogram |
| `POST /api/runs` | Queue planning with `{"request":"Compare all three models"}`. Include `parent_run` for a follow-up in the same server session. |
| `GET /api/runs` and `GET /api/runs/{id}` | Run history or one run's plan, status, and reports |
| `POST /api/runs/{id}/approvals/plan` | Approve or decline with an explicit JSON boolean, for example `{"approved":true}`. |
| `POST /api/runs/{id}/approvals/outliers` | Decide separately whether to apply the flagged training mask. |
| `GET /api/runs/{id}/events` | Stream sequenced JSON events over SSE. Reconnect with `Last-Event-ID` or `?after=`. |
| `GET /api/runs/{id}/results` | Completed comparison with parameters and metrics |
| `GET /api/runs/{id}/results/predictions?limit=20` | Holdout prediction examples |
| `GET /api/runs/{id}/exports/{artifact}` | Download `results.json`, `metrics.csv`, or `predictions.csv`. |

Wait for the `approval_ready` event or a pending approval status with
`busy: false` before submitting a decision. Completed runs remain readable
after restart. A pending or running workflow needs its original server
session to continue. Run the API tests with
`backend/.venv/bin/python -m unittest discover -s tests -v`.

## Start the browser workbench

Start FastAPI on port 8000 using the command above. In a second terminal,
run these commands from the repository root.

```bash
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open <http://localhost:5173>. Vite forwards `/api` requests to the local FastAPI
server. Use `npm --prefix frontend run build` to type-check and build the app.

- **Dataset Manager** displays the PhiUSIIL class counts, feature histograms,
  and paginated samples with a label filter.
- **Workflow Runner** submits a natural-language request, displays the plan,
  and presents plan and outlier approvals when they are ready. Clear
  `Run Outlier Detection Agent` before proposing a plan to skip that stage
  and train on all selected rows. Its agent
  activity stream replays saved events after a refresh. A completed run in
  the current server session can be used for a follow-up.
- **Results & Analysis** compares the three classifiers, shows confusion
  matrices and holdout example predictions, and exports metric charts as SVG
  alongside CSV and JSON reports.

## Private access and hosting

Set `APP_PASSWORD` to a strong random value in `backend/.env` for local use.
The sign-in form uses that password for a single operator account.
Unconfigured servers deny protected API requests. The API checks the session
on workflow requests, event streams, and downloads. Sessions expire after
eight hours and end on sign-out or server restart.

For a hosted instance, set `APP_PASSWORD`, `APP_ORIGIN` (your exact public
HTTPS origin), and `GEMINI_API_KEY` as backend environment secrets or settings.
Build the frontend with `npm --prefix frontend ci` and
`npm --prefix frontend run build` before starting FastAPI. FastAPI serves the
built frontend at the same origin as the API. Use one Uvicorn server process
and the host's HTTPS proxy. Include the PhiUSIIL CSV on the server and use
persistent disk for `data/runs/` if completed runs need to survive restarts.

Failed logins are limited per client IP in the API process. For a public
instance, apply request limits at the hosting edge as well. The host must have
enough memory for the full dataset and training processes.

## Reproduce the performance experiments

Use the saved seed-42 grouped split. Install the optional experiment dependencies
with `python -m pip install -r backend/requirements-experiments.txt` in the
backend environment. Run the commands from the repository root.

```bash
backend/.venv/bin/python -m backend.experiments prepare
backend/.venv/bin/python -m backend.experiments keep
backend/.venv/bin/python -m backend.experiments tune
backend/.venv/bin/python -m backend.experiments telemetry
backend/.venv/bin/python -m backend.experiment_report
```

Review `data/runs/task8/proposal.json` before approving any outlier exclusions.
After approval, pass its SHA-256 to
`python -m backend.experiments exclude --approve-proposal <sha256>`, then
regenerate the report. This applies only the fingerprinted training masks
and leaves the source and holdout unchanged. Use `--output` to reproduce the
experiments in a new directory.

The model benchmarks run locally without Gemini. The telemetry command reads
completed workflow logs for the same source CSV. It includes measured specialist
elapsed time, model call counts, and LLM wall time (including provider pacing).
Run the agent workflows separately to collect live telemetry for any missing
training size. The output includes CSV tables, plots, and a performance PDF.

## Project status

Task 1 verifies sequential delegation and model-call logging with two agents.
Task 2 creates a reproducible holdout. Task 3 prepares features and proposes
training outliers for approval. Task 4 compares the three baseline classifiers.
Task 5 connects the tools to the seven-agent CLI workflow. Task 6 serves it
over FastAPI and SSE. Task 7 adds the three browser screens. See the [approved architecture](docs/architecture.md),
[project proposal](docs/project-proposal.md), and
[course requirements](docs/project-requirements.md) for details.
