# Project Overview

BLM3120 – Information Retrieval and Web Search.
Multi-Agent AI System for Phishing Website
Detection and Algorithm Performance Comparison.

## Sources of Truth
- docs/project-requirements.md
- docs/project-requirements.pdf
- docs/project-proposal.md
- docs/architecture.md

Follow the professor's original requirements.
Do not silently change the project scope.

## Technology Stack
- Backend: Python, FastAPI
- Frontend: React, TypeScript, Vite, Tailwind CSS
- Agentic AI: Hugging Face smolagents
- LLM: Google Gemini API, initially free tier
- Data processing: Pandas, NumPy
- Machine learning: Scikit-learn
- Visualization: Recharts
- Real-time monitoring: SSE
- Storage: Local filesystem

## Dataset
PhiUSIIL Phishing URL Dataset from UCI.
235,795 records.

## Machine Learning Algorithms
1. Gaussian Naive Bayes
2. Decision Tree
3. Linear SVM

## Agent Architecture
Implement seven smolagents agents:
- Main orchestration agent
- Data transformation agent
- Data filtering agent
- Feature extraction agent
- Outlier detection agent
- Algorithm execution agent
- Evaluation agent

All agents must consult an LLM.
Only the main agent may delegate tasks.
Task agents execute sequentially and return reports.
All computations must use Python tools.
Never send the full dataset to the LLM.
Require user approval before starting the workflow
and before permanently removing data.
Log every LLM call, response and duration.

## Required GUI
1. Dataset Manager
2. Workflow Runner and Agent Monitor
3. Results and Analysis

Support natural language instructions, progress
monitoring, user approvals, follow-up experiments
and result export.

## Evaluation
Measure accuracy, precision, recall, F1-score,
runtime, memory usage and LLM overhead.
Compare dataset sizes, algorithm parameters and
results with and without outlier detection.
Prevent training/test data leakage.

## Development Rules
- Keep the architecture simple and modular.
- Do not expose or commit API keys.
- Use environment variables for secrets.
- Test Python tools independently.
- Explain major architectural decisions.
- Avoid unnecessary dependencies and overengineering.
- Individual URL prediction is optional.