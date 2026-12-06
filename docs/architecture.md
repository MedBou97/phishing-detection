# Approved architecture

The application compares Gaussian Naive Bayes, a Decision Tree, and a Linear SVM
on UCI's [PhiUSIIL dataset][uci] (235,795 records). Follow the professor's
[requirements](project-requirements.md) and the [proposal](project-proposal.md).
Prioritize the academic deliverables. Run locally with one FastAPI process and
one workflow worker, with the filesystem as storage.

## Responsibilities

- React, TypeScript, Vite, Tailwind CSS, and Recharts provide three screens.
  Dataset Manager shows summaries, distributions, and filterable samples.
  Workflow Runner & Agent Monitor handles natural-language requests, approvals,
  task status, start messages, and reports. Results & Analysis compares metrics,
  shows prediction examples, and exports tables and plots for the report.
- FastAPI serves commands and snapshots over REST and progress over SSE. The
  worker handles blocking agent and ML work. Sequence SSE events so the frontend
  can replay missed updates after a reconnect.
- Seven genuine smolagents `ToolCallingAgent` instances consult the configured
  LLM. The main agent proposes the plan, chooses the next task agent and its
  instructions, reviews each report with the LLM, decides whether to continue
  or retry, and summarizes the run. Task agents call their own Python tools
  and report back. Python enforces allowed transitions, validated parameters
  and reports, approvals, and one active delegation at a time. The main agent
  makes the workflow decisions within those constraints.
- Pandas, NumPy, and scikit-learn tools own calculations and produce artifacts.
  Agents receive summaries, counts, and artifact references. Keep the dataset
  local and immutable. Record every LLM request, response or failure, duration,
  and agent identity in a local audit log. Keep credentials in environment
  variables. Start with Gemini's free tier and check active project quotas
  before full implementation.

| Task agent | Tool work and report |
| --- | --- |
| Data transformation | Normalize types, formats, encodings and missing values. Report before/after row and feature counts. Learn imputation parameters later on training data. |
| Data filtering | Exclude invalid, duplicate and irrelevant rows from working data. Create the holdout and report exclusions, split sizes and class counts. |
| Feature extraction | Fit training-only preprocessing and transform both partitions. Report feature names, types and counts. |
| Outlier detection | Fit a documented method on training data and report flagged counts and parameters. Propose a training mask for approval. |
| Algorithm execution | Fit all three classifiers and save holdout predictions. Report parameters, runtime and memory measurements. |
| Evaluation | Compute metrics from saved predictions and report results and comparison artifacts. |

## Approvals and state

The main agent presents a versioned plan and waits for explicit approval before
starting work. Require a separate explicit approval before excluding detected
training outliers, including when applying a reversible mask. Permanent data
removal also requires explicit approval. Keep the source CSV immutable.
Persist the run plan, stage, pending approval, reports, and events. Validate
each decision against the pending approval and make duplicate submissions safe.
A follow-up creates a linked plan for approval. Reuse compatible stage outputs
and rerun affected stages only. Use simple stage checkpoints and explicit retry.

## Experiment protocol

- Deduplicate before splitting and check whether repeated domains call for a
  group-aware split. Record row assignments and seeds. Audit derived features
  for label dependence, including TLDLegitimateProb, before inclusion.
- Fit preprocessing, imputation, encoding, scaling and outlier detection only
  on training data. Keep a fixed holdout for comparable final evaluations.
  Compute accuracy, precision, recall, F1 and confusion matrices with phishing
  explicitly designated as positive (UCI label 0).
- Compare nested seeded training sizes (10%, 50%, 100%), model parameters, and
  outlier detection enabled/disabled. Choose parameters using training-only
  validation. Use paired significance testing where applicable.
- Measure each algorithm's runtime and memory usage, each agent's execution
  time at each dataset size, and per-agent LLM call counts and durations.
  Report scalability with tables and plots.

## Repository and milestones

Keep agent definitions in `backend/agents`, provider configuration and logging
in `backend/models`, deterministic computations in `backend/tools`, and add
`backend/workflow` and `backend/api` for the worker, state and endpoints.
Use `frontend/src/pages` for the three screens, `data` for local inputs,
`results` for run artifacts, and `tests` for independent verification.

1. Prove a main agent can delegate sequentially to a test agent that calls a
   Python tool. Verify call logs, live Gemini tool calling and active quotas.
2. Implement and independently test deterministic data preparation, modeling,
   and evaluation tools. Exercise leakage checks on a small fixture.
3. Wire all seven agents, approvals, state, and SSE to the three GUI screens.
   Exercise a full run and a parameter-only follow-up.
4. Run the experiments, export results, and capture all three screens, prompts,
   and agent interactions for the 2–5 page report. Rehearse a live modification.
   Submit the source and report by 23:59 on December 13, 2026.

Individual URL prediction is optional and follows the mandatory deliverables.

[uci]: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
