"""Two smolagents agents that execute a small, verifiable delegation plan."""

from pathlib import Path

from smolagents import Model, ToolCallingAgent, tool
from smolagents.monitoring import LogLevel

from backend.models.prototype_model import AuditedModel
from backend.tools.prototype_tools import word_count

SAMPLES = {"first": "red green blue", "second": "quiet morning"}
PLAN = "Delegate two word counts, one at a time, and review both reports."
TASK = (
    "Use delegate_word_count once per sample, starting with first and then second. "
    f"The sample texts are {SAMPLES!r}. Pass the sample ID and write an instruction "
    "asking the task agent to count the words in that sample. After each report, "
    "review it before making another tool call. Then use final_answer with "
    "the two counts in sample order as a string, separated by a comma."
)


def run_prototype(provider: Model, log_path: Path) -> str:
    reports: dict[str, int] = {}
    tool_results: list[tuple[str, int]] = []

    @tool
    def count_words(text: str) -> int:
        """Count the words in the assigned text with Python.

        Args:
            text: The exact text supplied by the main agent.
        """
        count = word_count(text)
        tool_results.append((text, count))
        return count

    task_agent = ToolCallingAgent(
        name="word_count_agent",
        description="Counts words with a Python tool and reports the count.",
        model=AuditedModel(provider, "word_count_agent", log_path),
        tools=[count_words],
        max_steps=4,
        max_tool_threads=1,
        verbosity_level=LogLevel.ERROR,
    )

    @tool
    def delegate_word_count(sample_id: str, instruction: str) -> str:
        """Run the word-count agent synchronously and return its checked report.

        Args:
            sample_id: The approved sample to count, first or second.
            instruction: The main agent's instruction to the task agent.
        """
        if sample_id not in SAMPLES or sample_id in reports:
            raise ValueError("Choose an approved sample with no completed report.")
        if sample_id == "second" and "first" not in reports:
            raise ValueError("Finish the first delegation before starting the second.")

        text = SAMPLES[sample_id]
        tool_results.clear()
        print(f"Starting {sample_id} delegation", flush=True)
        result = task_agent.run(
            f"{instruction}\nExact sample: {text!r}. Call count_words with the exact "
            "sample and report its numeric result using final_answer.",
            return_full_result=True,
        )
        if (
            result.state != "success"
            or len(tool_results) != 1
            or tool_results[0][0] != text
            or str(result.output).strip() != str(tool_results[0][1])
        ):
            raise ValueError("Task report did not match one Python tool execution.")
        reports[sample_id] = tool_results[0][1]
        report = f"{sample_id}: count={reports[sample_id]}"
        print(f"Received {report}", flush=True)
        return report

    main_agent = ToolCallingAgent(
        name="main_agent",
        model=AuditedModel(provider, "main_agent", log_path),
        tools=[delegate_word_count],
        max_steps=6,
        max_tool_threads=1,
        verbosity_level=LogLevel.ERROR,
    )
    result = main_agent.run(TASK, return_full_result=True)
    answer = str(result.output).strip()
    if (
        result.state != "success"
        or list(reports) != list(SAMPLES)
        or [part.strip() for part in answer.split(",")]
        != [str(count) for count in reports.values()]
    ):
        raise RuntimeError(
            "The main agent did not return both checked reports. Inspect the audit log."
        )
    return answer
