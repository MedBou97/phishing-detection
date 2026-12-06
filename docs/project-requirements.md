BLM3120 – Information Retrieval and Web Search

Term Project
Fall 2026

1. Project Overview
In this project, you will design and implement a multi-agent application that carries out a complete
data science workflow on a web mining dataset. The application must be built with an agentic AI
library. A main agent manages the workflow, a separate agent is created for each task of the workflow,
and three distinct algorithms of one algorithm family are applied to the same dataset. The family is
your choice: association rule mining, class association rule mining, sequential pattern mining,
unsupervised learning, supervised learning, or ranking. You will evaluate the performance of the three
algorithms quantitatively and present the results through a graphical user interface.
The project can be done individually or in a group of two students.
The project requires you to deeply understand three core concepts:
• Agentic AI: building an application from cooperating agents, where a main agent delegates
tasks to task agents and receives their reports.
• Data Science Workflow: transforming, filtering and enriching raw data (feature extraction,
outlier detection) before mining or learning from it.
• Web Mining Algorithms: applying several algorithms of the same family to the same data
and comparing them with measures appropriate to that family.

2. System Architecture
Your application must consist of the following interconnected components. The required design is
shown in Figure 1.

Figure 1. Design of the multi-agent data science workflow.

2.1 Agentic AI Library
The whole workflow must be implemented with an agentic AI library of your choice:
• You may use smolagents (Hugging Face), Deep Agents (LangChain), or a comparable
agentic AI library.
• The main agent and all task agents must be agents of the chosen library.
• The data operations must be implemented as tools (Python functions) that the agents call.
• Any language model supported by the library may be used (hosted or local).
2.2 Main Agent
A main agent responsible for managing the main process of the workflow:
• Create a separate task agent for each task of the workflow.
• Start one task agent at a time and wait for its report.
• Check the report, then start the next task agent (or repeat the task if it failed).
• Keep a log of all start messages and reports, and produce the final result summary.
2.3 Task Agents (6 Agents)
You will implement six task agents. Each task agent performs one task, reports back to the main
agent when it finishes, and never starts another task agent itself:
Agent 1 – Data Transformation
• Load the raw dataset and convert it into a clean, uniform table (types, encodings, formats,
missing values).
• Report the number of records and features before and after the transformation.
Agent 2 – Data Filtering
• Remove invalid, duplicate and irrelevant records.
• Where the chosen family requires it, set aside a test (hold-out) part of the data; report the
sizes.
Agent 3 – Feature Extraction
• Build the representation required by the chosen algorithm family (e.g., feature vectors,
transactions of items, sequences, term weights, a link graph).
• Report the number and type of the extracted features, items or nodes.
Agent 4 – Outlier Detection
• Detect outliers or noise in the data with a stated method and handle them (e.g., abnormal
records, robot sessions, extremely rare or frequent items).
• Report the method used and the number of outliers found.
Agent 5 – Algorithm Execution
• Run the three algorithms of the chosen family on the prepared data (see Section 2.4).
• Report the parameters and the execution time of each algorithm.
Agent 6 – Evaluation
• Evaluate the results of the three algorithms with the measures of the chosen family; use the
test (hold-out) data where applicable.
• Report the evaluation results of each algorithm.

2.4 Algorithm Comparison (3 Algorithms)
Choose one of the following algorithm families. Three different algorithms of the chosen family must
be run on the same dataset and evaluated under identical conditions:

The algorithms in the table are examples; you may propose others of the same family. The three
algorithms are:
Algorithm 1 – Baseline Algorithm
• Use a classical or widely-known algorithm of the chosen family.
• Record execution time, resource usage, and output quality metrics.
Algorithm 2 – Alternative Algorithm
• Use a second algorithm with different computational characteristics.
• Document key differences in assumptions and complexity.
Algorithm 3 – Advanced Algorithm
• Use a third, more advanced algorithm of the same family.
• Compare directly against Algorithms 1 and 2 using the same evaluation measures.
2.5 User Interaction
The user works with the application in natural language and communicates only with the main agent:
• The user states the goal and the constraints of the work (dataset, algorithm family, the three
algorithms, main parameters). The user does not call tools or task agents directly.
• The main agent presents its plan and asks for the approval of the user before it starts the
workflow.
• The main agent asks for approval before a decision that changes the data permanently
(e.g., removing outliers).
• The user can follow the progress of the workflow and, after the results, give follow-up
requests (e.g., change a parameter, run a part of the workflow again).
Algorithm Family Example Algorithms Typical Evaluation Measures
Association Rule Mining Apriori, FP-Growth, Eclat Number of frequent itemsets and rules;
support, confidence, lift; runtime for
different minimum support values

Class Association Rule
Mining

CBA, CMAR, CPAR Number of class association rules;
accuracy of the rule-based classifier on
the test set

Sequential Pattern Mining GSP, PrefixSpan, SPADE Number of sequential patterns; runtime
for different minimum support values;
next-item prediction on hold-out
sequences

Unsupervised Learning k-means, hierarchical
clustering, DBSCAN

Silhouette coefficient; entropy and purity
where class labels exist

Supervised Learning Naive Bayes, decision tree,

SVM, k-NN

Accuracy, precision, recall, F1-score on
the test set

Ranking TF-IDF (vector space),
BM25, PageRank, HITS

Precision@k, MAP, NDCG; agreement
between the rankings

An example of the interaction between the user and the application (the numbers are illustrative):
User: Apply sequential pattern mining to the clickstream dataset in data/sessions.csv. Use GSP,
PrefixSpan and SPADE with a minimum support of 1%. Remove robot sessions and compare the
three algorithms.
Main agent: My plan: (1) data transformation, (2) data filtering, (3) feature extraction: build one
sequence of pages per user session, (4) outlier detection: robot sessions, (5) algorithm
execution: GSP, PrefixSpan, SPADE, (6) evaluation. Shall I start?
User: Yes, start.
Main agent: The Outlier Detection agent reports that 412 of 18,650 sessions look like robot
sessions. Shall I remove them?
User: Yes, remove them.
Main agent: The workflow is finished. The three algorithms found the same 236 sequential
patterns. PrefixSpan was the fastest (4.1 s) and GSP the slowest (37.5 s). The details are on the
Results & Analysis screen.
User: Lower the minimum support to 0.5% and run only the last two agents again.
Main agent: I am starting the Algorithm Execution agent and then the Evaluation agent again
with a minimum support of 0.5%.
2.6 Communication with the Language Model
Every agent, including the main agent, decides its next step by consulting a language model (LLM).
You must design this communication:
• Each agent sends to the LLM its role and rules, the list of the tools it may use (for the main
agent: the list of the task agents), its task, and the steps taken so far with their results.
• The LLM answers with the next action: a tool call (for the main agent: starting a task agent)
or the final answer (the report).
• The main agent consults the LLM to decide which task comes next, which instruction to give
to the task agent, and whether the received report is acceptable.
• A task agent consults the LLM to decide which tool to run with which parameters, whether
its task is finished, and what to report.
• The dataset itself must not be sent to the LLM. Only file paths, counts, small samples and
summary statistics may be sent.
• All computations must be done by the tools. The numbers in the reports must come from the
tools, not from the LLM.
• Record every LLM call (agent, message sent, answer received, duration) in the log.
2.7 Graphical User Interface (GUI)
Your application must include a GUI (web-based, desktop, or notebook-based) with the following
three screens:
Screen 1 – Dataset Manager
• Display dataset statistics: number of records, summary of features or items, and their
distributions.
• Allow basic filtering and exploration of data samples.
Screen 2 – Workflow Runner & Agent Monitor
• Enter the task in natural language, start the workflow, and answer the questions of the main
agent.
• Show which task agent is currently running.
• Display the messages between the main agent and the task agents (start messages and
reports).
• Display real-time progress and status of each task.
Screen 3 – Results & Analysis

• Present side-by-side evaluation measures of all three algorithms (quality measures,
runtime, etc.).
• Display output examples (e.g., discovered rules, sequential patterns, clusters, predictions,
top-ranked pages).
• Visualize results with charts and comparison tables.
• Export results and plots for inclusion in the final report.

3. Dataset Requirements
You are free to choose your own dataset, but it must be publicly available and suitable for a web
mining problem. The dataset must meet the following criteria:
• Must be selected from a public repository such as Kaggle, UCI ML Repository, or similar.
• Must be directly relevant to a web mining problem and suitable for the chosen algorithm
family (e.g., transactions for association rules, user sessions for sequential patterns,
labelled records for supervised learning, documents with queries or a link graph for ranking).
• Provide the source URL in your proposal and final report.

4. Performance Analysis
You must conduct and report a thorough performance analysis including:
• Execution time of each task agent and of each algorithm for different dataset sizes (e.g.,
10%, 50%, 100% of dataset).
• Quality measures of each algorithm that are appropriate to the chosen family (see the table
in Section 2.4).
• Effect of the main parameter of the family (e.g., minimum support, number of clusters,
number of ranked results).
• Effect of the outlier detection step: results of the three algorithms with and without it.
• Memory usage and scalability characteristics.
• Number of LLM calls and time spent by the main agent and by each task agent.
• Statistical significance testing where applicable.
• Visual comparison: bar charts, runtime curves, confusion matrices, cluster plots, or
equivalent.
All results must be presented as tables and graphs in the final report.

5. Step 1 – Submit a Proposal
Write a 1-page project proposal. The proposal is free-format but cannot exceed one page. Use your
best judgement regarding margins and font size. The proposal should be concise, concrete, focused
and to the point. It must answer the following basic questions:
• Why? Motivate your idea: is it interesting, important, and relevant to web mining?
• What? Exactly what problem do you propose to solve, which algorithm family do you
choose, and which three algorithms will you run?
• How? State your agentic AI library, your agents, your evaluation procedure, measures, and
dataset.
• When? Provide a realistic milestone-based timetable from now until the submission
deadline.
The proposal must also include:

• Dataset description: name, source URL, format, and record count.
• Justification: why this dataset and problem are suitable for web mining and for the chosen
algorithm family.
• Group members: full name and student ID of each student (maximum 2 students per group).
Proposal Due Date: Hard copy must be submitted in class on Monday, 30 November 2026.

6. Step 2 – Final Submission
Implement your complete system and write a project report (minimum 2 pages, maximum 5 pages,
excluding figures and references). The report must cover:
• Motivation, goals, and implementation environment (language, agentic AI library and
version, language model, OS).
• Description of the selected dataset.
• Design diagram of your system showing the main agent, the task agents and the order of
the messages between them.
• Detailed explanation of each task agent (task, tools, input, output, report).
• The instructions (prompts) given to the main agent and to each task agent, and an example
of the messages exchanged between an agent and the LLM.
• An example of the interaction between the user and the application.
• The chosen algorithm family and a detailed explanation of each of the three algorithms
(assumptions, complexity, parameters).
• Use case scenario with screenshots of all three GUI screens.
• Performance evaluation results with tables and charts.
• Discussion: which algorithm performed best and why? What are the trade-offs?
• Technical challenges encountered and how they were resolved.
• Conclusions and future work.
6.1 Submission Instructions
• Submit all source files and the report as a single .zip file.
• Filename format: TP_StudentID.zip (for a group of two: TP_StudentID1_StudentID2.zip)
• Send to: blm3581ir@gmail.com
• Email subject: [TermProject] StudentID – Full Name
Final Submission Deadline: Sunday, 13 December 2026, by 11:59 PM (midnight).
6.2 Late Submission Policy
Late submissions will incur a grading penalty. Projects submitted after the deadline will be graded with
a deduction proportional to the delay. No exceptions will be made without prior approval from the
instructor.

7. Step 3 – Demonstration and On-the-Spot Modification
After the final submission, you will demonstrate your application in class:
• Run your application on your own computer: enter the task, and show the workflow of the
agents and the results.
• You will then be asked to make a small modification to your application on the spot (e.g.,
change a parameter and run the workflow again, add a field to the report of a task agent,
switch a task agent off) and to explain its effect on the results.

• The modification is not announced in advance. You are expected to know your own
application well enough to make it within a few minutes.
• Each demonstration takes about 4–5 minutes.
• In a group of two, both students must be present, and either of them may be asked to make
the modification.
• The order of the demonstrations will be announced on the course web site.
Demonstrations: In class on Monday, 14 December 2026 and Monday, 21 December 2026.

8. Timeline
Date Milestone
Monday, 23 November 2026 Announcement of the term project
Monday, 30 November 2026 Step 1 – Proposal due (hard copy, in class)
Sunday, 13 December 2026, 11:59
PM

Step 2 – Final submission (source files and report)
Monday, 14 December 2026 Step 3 – Demonstrations and on-the-spot modifications (first

part)

Monday, 21 December 2026 Step 3 – Demonstrations and on-the-spot modifications

(second part)