Information Retrieval and Web Search 
Project Title: Multi-Agent AI System for Phishing Website Detection and Algorithm Performance Comparison 
Group Members: 
• Mohamed Abdellahi Bou – 23011935 
• Mustafa Küçük – 24011016 
1. Motivation (Why?) 
Phishing websites represent a significant cybersecurity threat by attempting to steal sensitive information, credentials, 
and financial data. Traditional detection methods may struggle to identify previously unseen phishing websites. This 
project aims to investigate the effectiveness of supervised machine learning algorithms in detecting phishing websites 
through an agentic AI-based web mining workflow. 
2. Project Objective (What?) 
The proposed system will classify websites as legitimate or phishing and compare three supervised learning algorithms 
under identical experimental conditions: 
• Gaussian Naive Bayes – Baseline algorithm. 
• Decision Tree – Alternative algorithm. 
• Linear Support Vector Machine (Linear SVM) – Advanced algorithm. 
3. Methodology (How?) 
The application will be developed using Python, Hugging Face smolagents, Pandas, NumPy, Scikit-learn, FastAPI and 
React. All agents will consult a hosted LLM API for decision-making and tool selection, while Python tools will perform 
the actual computations. 
The system will consist of one main agent and six specialized task agents responsible for data transformation, data 
filtering, feature extraction, outlier detection, algorithm execution and evaluation. The main agent will coordinate the 
workflow sequentially, validate task reports and manage user approvals. Users will interact with the main agent through 
natural language instructions, approve execution plans and request follow-up experiments. 
Dataset: PhiUSIIL Phishing URL Dataset, UCI Machine Learning Repository. 
Source: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset 
Format and size: CSV, 235,795 records and 54 features, including 134,850 legitimate and 100,945 phishing URLs. The 
dataset is suitable for supervised web mining because it contains labeled website records with URL and webpage-related 
features. 
Evaluation: The algorithms will be compared using accuracy, precision, recall, F1-score, execution time and memory 
consumption on a held-out test set. Experiments will investigate dataset sizes, algorithm parameters, the impact of 
outlier detection, scalability and LLM communication overhead. Statistical significance will be assessed where applicable. 
The GUI will include three screens: Dataset Manager, Workflow Runner & Agent Monitor, and Results & Analysis, 
supporting real-time monitoring and result visualization and export. 
4. Development Schedule (When?) 
Date 
Milestone 
December 6–7 Dataset preparation and agent framework setup 
December 8–9 Task agent and algorithm implementation 
December 10–11 Agent orchestration and GUI integration 
December 12 
Performance experiments and analysis 
December 13 
Final report, testing and submission 