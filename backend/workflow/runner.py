"""Seven-agent coordination, approval gates, and local run records."""

import json
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

# Model represents the LLM (i.e., Gemini), ToolCallingAgent is the agent that can call tools,
# and tool is a decorator for exposing functions as agent tools.
from smolagents import Model, ToolCallingAgent, tool
from smolagents.monitoring import LogLevel
from smolagents.utils import AgentGenerationError

from backend.models.prototype_model import AuditedModel
from backend.workflow.stages import StageTools, write_json

STAGES = (
    ("transform", "Load and validate the source snapshot."),
    (
        "filter",
        "Filter invalid and duplicate rows and establish the fixed holdout.",
    ),
    (
        "extract_features",
        "Build numeric features with training-only fitted preprocessing.",
    ),
    (
        "detect_outliers",
        "Propose training outliers and report the counts. Exclude nothing.",
    ),
    (
        "execute_algorithms",
        "Fit the three models and persist predictions on the holdout.",
    ),
    (
        "evaluate",
        "Score the saved predictions with phishing as the positive class.",
    ),
)


# Each Workflow instance is like an experiment run with status
class Workflow:
    def __init__(
        self,
        provider: Model,
        source: Path,
        output: Path,
        previous: "Workflow | None" = None,
        *,
        detect_outliers: bool | None = None,
    ):
        output.mkdir(parents=True)
        self.output = output
        self.source = source
        self.provider = provider
        self.previous = previous
        if detect_outliers is None:
            detect_outliers = (
                previous.plan.get("detect_outliers", True) if previous else True
            )
        self.detect_outliers = detect_outliers
        # tracking the state of the workflow {"planning", "awaiting_plan_approval", "running",
        #  "awaiting_outlier_approval", "completed", "declined", "failed", "paused"}
        self.status = "planning"
        self.plan = None  # parameters given by user or copied from previous run
        self.summary = None
        self.reports = {}  # reports from each stage {report_name: report_dict}, report is added the candidate(stage, report) is accepted
        self.attempts = {}  # {stage_name: # of attempts}
        self.candidate = None  # {stage_name: report_dict} decide if report is accepted (added to self.reports) or rejected (retry the stage)
        self.outlier_decision = None

        """
            these are the six agents
            make_specialist()
                └── make_agent()
                   └── ToolCallingAgent() {tools: run_stage()}
        """
        self.specialists = {
            name: self.make_specialist(name, description)
            for name, description in STAGES
        }

        """
            make_main()
                └── make_agent()
                    └── ToolCallingAgent() {tools: submit_plan(), delegate(), review_stage()}
        """
        self.main = self.make_main()
        self.record("created")

    def record(self, event: str, **details) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **details,
        }
        with (self.output / "events.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, allow_nan=False) + "\n")

        write_json(
            self.output / "workflow.json",
            {
                "status": self.status,
                "plan": self.plan,
                "reports": self.reports,
                "summary": self.summary,
                "outlier_decision": self.outlier_decision,
                "parent_run": self.previous.output.name if self.previous else None,
            },
        )

    def make_agent(
        self,
        name: str,
        instructions: str,
        tools: list,
        max_steps: int,
    ) -> ToolCallingAgent:
        """this method is called by make_specialist that creates one general tool depending of the name
        of the stage and the description of the stage as instructions and return a ToolCallingAgent"""
        return ToolCallingAgent(
            name=name,
            instructions=instructions,
            tools=tools,
            model=AuditedModel(
                self.provider,
                name,
                self.output / "llm.jsonl",
            ),
            max_steps=max_steps,
            max_tool_threads=1,
            verbosity_level=LogLevel.ERROR,
        )

    def make_specialist(self, name: str, description: str) -> ToolCallingAgent:
        @tool
        def run_stage() -> str:
            """Execute this specialist's assigned Python operation and get the report."""
            if self.tool_started:
                raise ValueError("Use the report already returned by this tool.")
            self.tool_started = True
            try:
                self.tool_report = getattr(self.tools, name)()
            except Exception as error:
                # Expose the failure type to the agents without forwarding data from exceptions.
                self.record(
                    "stage_error",
                    stage=name,
                    error_type=type(error).__name__,
                )
                self.tool_report = None
                return f"Python operation failed ({type(error).__name__})."
            return json.dumps(self.tool_report, allow_nan=False)

        return self.make_agent(
            f"{name}_agent",
            f"{description} Call run_stage once. Review its output. Use final_answer with "
            "the exact string report_ready if it succeeded, or failed if it failed.",
            [run_stage],
            4,
        )

    def make_main(self) -> ToolCallingAgent:
        # The main agent validates the params and calls this function after interpreting
        # the user's natural language request
        @tool
        def submit_plan(
            training_percent: int,
            tree_depth: int,
            svm_c: float,
            nb_smoothing: float,
            exclude_outliers: bool,
        ) -> str:
            """Assign the llm-generated plan to the self.plan and return it as json for human approval.

            Args:
                training_percent: Percentage of the training partition, integer 1 to 100.
                tree_depth: Decision Tree maximum depth, or 0 for unrestricted.
                svm_c: Positive Linear SVM C parameter.
                nb_smoothing: Positive Gaussian Naive Bayes variance smoothing.
                exclude_outliers: Whether to request separate approval to exclude flagged rows.
            """
            if self.status != "planning" or self.plan is not None:
                raise ValueError("The plan can only be submitted once during planning.")
            if (
                type(training_percent) is not int
                or not 1 <= training_percent <= 100
                or type(tree_depth) is not int
                or not 0 <= tree_depth <= 100
                or not 0 < svm_c <= 1_000_000
                or not 0 < nb_smoothing <= 1
                or type(exclude_outliers) is not bool
            ):
                raise ValueError("Plan parameters outside their supported ranges.")
            self.plan = {
                "training_percent": training_percent,
                "detect_outliers": self.detect_outliers,
                "exclude_outliers": self.detect_outliers and exclude_outliers,
                "parameters": {
                    "gaussian_nb": {"var_smoothing": nb_smoothing},
                    "decision_tree": {"max_depth": tree_depth or None},
                    "linear_svm": {"C": svm_c},
                },
            }
            return json.dumps(self.plan)

        @tool
        def delegate(stage: str, instruction: str) -> str:
            """Start the next eligible specialist and wait for its report.

            Args:
                stage: Stage identifier selected from the workflow.
                instruction: An instruction for this specialist based on the approved plan.
            """
            return self.delegate(stage, instruction)

        @tool
        def review_stage(accept: bool, reason: str) -> str:
            """Review the current report before continuing or requesting a retry.

            Args:
                accept: Whether the specialist completed its Python operation successfully.
                    Accept a valid outlier proposal even while human exclusion approval is pending.
                reason: Brief explanation based on the report.
            """
            if self.status != "running" or self.candidate is None:
                raise ValueError("There is no outstanding stage report to review.")
            if type(accept) is not bool or not reason.strip():
                raise ValueError("Provide a boolean decision and a reason.")
            stage, report = self.candidate
            if accept and report is None:
                raise ValueError("A failed stage cannot be accepted.")
            self.candidate = None
            if accept:
                self.reports[stage] = report
                if (
                    stage == "detect_outliers"
                    and self.plan["exclude_outliers"]
                    and report["flagged"]
                ):
                    self.status = "awaiting_outlier_approval"
                self.record(
                    "stage_accepted",
                    stage=stage,
                    reason=reason,
                )
                self.skip_disabled_detection()
                if self.status == "awaiting_outlier_approval":
                    return "Paused. Use final_answer to ask for human approval before exclusion."
                return f"Accepted {stage}. Next eligible stage: {self.next_stage()}."
            self.record(
                "stage_retry_requested",
                stage=stage,
                reason=reason,
            )
            return f"Rejected {stage}. Retry this stage if attempts remain."

        return self.make_agent(
            "main_agent",
            "Coordinate PhiUSIIL model comparisons. Only the human can approve a plan or outlier "
            "exclusion. Select a stage with delegate, generate a focused instruction, and review "
            "its report with review_stage before choosing the next action. Never request raw rows. "
            "Use final_answer only for the requested plan summary, a human approval question, "
            "an unrecoverable error, or the final comparison after accepting evaluate.",
            [submit_plan, delegate, review_stage],
            22,
        )

    def skip_disabled_detection(self) -> None:
        if (
            not self.plan.get("detect_outliers", True)
            and self.next_stage() == "detect_outliers"
        ):
            reason = "Outlier detection was disabled in the approved plan."
            self.reports["detect_outliers"] = {"skipped": True, "reason": reason}
            self.record("stage_skipped", stage="detect_outliers", reason=reason)

    def next_stage(self) -> str | None:
        return next(
            (name for name, _ in STAGES if name not in self.reports),
            None,
        )

    def delegate(self, stage: str, instruction: str) -> str:
        """checks if max retry limit isn reached the call the agent of the stage to run its tool,
        and create a candidate report, then return to the main agent that will call review_stage()
        tool to accept or reject the report, if accepted, it will be added to self.reports
        """
        if self.status != "running" or self.candidate is not None:
            raise ValueError(
                "Delegation requires approval and review of the previous report."
            )
        if stage != self.next_stage() or stage not in self.specialists:
            raise ValueError(f"Next eligible stage: {self.next_stage()}.")
        if not instruction.strip():
            raise ValueError("Give the specialist a task instruction.")
        attempts = self.attempts.get(stage, 0)
        if attempts >= 2:
            raise ValueError("The retry limit for this stage has been reached.")
        self.attempts[stage] = attempts + 1
        self.record(
            "stage_started",
            stage=stage,
            instruction=instruction,
            attempt=attempts + 1,
        )
        self.tool_started = False
        self.tool_report = None
        start = perf_counter()
        try:
            result = self.specialists[stage].run(
                f"{instruction}\nApproved plan: {json.dumps(self.plan)}",
                return_full_result=True,
            )
        except AgentGenerationError:
            report = None
        else:
            report = (
                self.tool_report
                if result.state == "success"
                and str(result.output).strip() == "report_ready"
                else None
            )
        self.candidate = (stage, report)
        self.record(
            "stage_report",
            stage=stage,
            duration_seconds=perf_counter() - start,
            report=report,
        )
        return (
            json.dumps(report)
            if report is not None
            else "Stage failed. Review and decide whether to retry."
        )

    def consult_main(self, prompt: str):
        try:
            return self.main.run(prompt, return_full_result=True)
        except AgentGenerationError as error:
            self.status = "failed"
            self.summary = str(error)
            self.record("failed", message=self.summary)
            return None

    def propose(self, request: str) -> str:
        """user submits a request in natural language, backend calls this method propose() with
        instructions and user request, the main agent run and returns a plan in json, call submit_plan()
        which assigns plan to self.plan, then the main agent run again to summarize and ask for plan
        approval with final_answer, then propose() make status = "awaiting_plan_approval"
        and return the summary to the user for approval.

        workflow.propose(request)
            └── self.consult_main(prompt)
                └── self.main.run(prompt)
                    └── LLM generation
                        └── submit_plan(llm_generated_plan)
        """
        if self.status != "planning":
            raise ValueError("This run already has a plan.")
        defaults = (
            self.previous.plan
            if self.previous
            else {
                "training_percent": 100,
                "tree_depth": 0,
                "svm_c": 1.0,
                "nb_smoothing": 1e-9,
                "exclude_outliers": False,
            }
        )
        result = self.consult_main(
            "Translate the user request into the configuration accepted by submit_plan. "
            "The comparison always includes Gaussian Naive Bayes, Decision Tree and Linear SVM. "
            "Preserve unspecified defaults. For a follow-up, read previous model parameters "
            "from the nested parameters object. Use tree_depth=0 for null. "
            "If a request cannot be expressed, explain without submitting a plan. "
            "After submitting, summarize and ask for plan approval with final_answer. "
            f"Outlier detection is set by the operator: {self.detect_outliers}. "
            "If disabled, send exclude_outliers=false and explain that the stage will be skipped. "
            "If exclusion is requested, explain the separate approval. "
            f"Defaults: {json.dumps(defaults)}\nUser request: {request}",
        )
        if result is None:
            return self.summary
        self.status = (
            "awaiting_plan_approval"
            if self.plan and result.state == "success"
            else "failed"
        )
        self.summary = str(result.output)
        self.record("plan_proposed", message=self.summary)
        return self.summary

    def decide_plan(self, approved: bool) -> None:
        """Apply the operator's decision and reuse compatible preparation after approval."""
        if self.status != "awaiting_plan_approval" or type(approved) is not bool:
            raise ValueError("No pending plan approval or invalid decision.")

        self.status = "running" if approved else "declined"
        self.record("plan_decision", approved=approved)
        if not approved:
            return
        self.tools = StageTools(self.source, self.output, self.plan)
        previous = self.previous
        if (
            previous
            and previous.status == "completed"
            and self.source == previous.source
            and self.plan["training_percent"] == previous.plan["training_percent"]
            and self.matches_source(previous)
        ):
            self.tools.reuse_prepared(previous.tools)
            for stage, _ in STAGES[:3]:
                self.reports[stage] = previous.reports[stage]
                self.record("stage_reused", stage=stage, parent=str(previous.output))

            self.skip_disabled_detection()
            detection = previous.reports.get("detect_outliers")
            if (
                self.plan["detect_outliers"]
                and detection
                and not detection.get("skipped")
            ):
                proposal = Path(detection.get("file", "outlier_proposal.csv"))
                if not proposal.is_absolute():
                    proposal = previous.output / proposal
                self.reports["detect_outliers"] = detection | {
                    "file": str(proposal.resolve())
                }
                self.record(
                    "stage_reused", stage="detect_outliers", parent=str(previous.output)
                )
                if self.plan["exclude_outliers"] and detection["flagged"]:
                    self.status = "awaiting_outlier_approval"
                    self.record(
                        "outlier_approval_required",
                        report=self.reports["detect_outliers"],
                    )

    # a helper to compare hashes to ensure we re working on the same unchanged dataset
    def matches_source(self, previous: "Workflow") -> bool:
        try:
            with self.source.open("rb") as file:
                digest = file_digest(file, "sha256").hexdigest()
        except OSError:
            return False
        return digest == previous.reports["transform"]["source_sha256"]

    def decide_outliers(self, approved: bool) -> None:
        """
        when user approve/decline exluding outliers, backend calls this method decide_outliers(),
        if approved, then status is running,
        """
        if self.status != "awaiting_outlier_approval" or type(approved) is not bool:
            raise ValueError("No pending outlier approval or invalid decision.")
        self.outlier_decision = approved
        # decide to keep outliers in stages.py execute_algorithms()
        self.tools.exclude_approved = approved
        self.status = "running"
        self.record("outlier_decision", approved=approved)

    def run_until_pause(self) -> str:
        if self.status != "running":
            raise ValueError("Execution requires an approved, runnable plan.")
        result = self.consult_main(
            f"Follow the approved plan: {json.dumps(self.plan)}. "
            "Order remaining stages by their dependencies. "
            f"Stages in dependency order: {', '.join(name for name, _ in STAGES if name not in self.reports)}. "
            "When detection is disabled, never delegate detect_outliers. Python records the skip. "
            f"Accepted reports: {json.dumps(self.reports)}. "
            f"Next eligible stage: {self.next_stage()}. "
            f"Human outlier decision, if supplied: {self.outlier_decision}. "
            "Delegate one eligible stage at a time and explicitly review it. "
            "Accept a successful outlier detection report even when human exclusion approval "
            "has not yet been requested. Acceptance validates the report and never authorizes "
            "exclusion. Pause only when review_stage returns Paused. "
            "After accepting evaluate, summarize the measured results without inventing numbers.",
        )
        if result is None:
            return self.summary
        self.summary = str(result.output)
        if self.status == "running":
            self.status = (
                "completed"
                if self.next_stage() is None and result.state == "success"
                else "failed"
            )
        self.record(self.status, message=self.summary)
        return self.summary
