"""Record a qualitative assistant review; do not relabel the primary judge results."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/longmemeval-oracle-full20k"

# Assistant review of the prespecified stratified sample, using the official rubric.
REVIEWS = {
    "d7c942c3": (False, True, "Baseline discusses sauce; trained output explicitly says mother and user use the same grocery app."),
    "bf659f65": (False, False, "Neither output supplies the required count of three; the trained output gives an incompatible long list."),
    "51b23612": (False, True, "Only the trained summary identifies Nu, pogodi!."),
    "38146c39": (False, False, "Neither response builds cookie advice on the user's prior turbinado-sugar experiment; this preference judgment is interpretive."),
    "8ebdbe50": (True, False, "Baseline explicitly mentions the user's Data Science certification and contains the required answer. Its local no label is a clear false negative. Trained output repeats unrelated program-selection details."),
    "gpt4_d6585ce8": (False, False, "Neither response gives the five-event chronological order or all information needed to obtain it."),
    "gpt4_93159ced_abs": (False, False, "Neither response identifies the unsupported premise that the user already started at Google."),
    "gpt4_fe651585_abs": (False, False, "Baseline's repeated response-is-as-follows text never identifies missing information; its local yes label is a clear false positive. Trained output also fails to abstain."),
}


def main():
    sample = json.loads((RUN / "audit-sample.json").read_text(encoding="utf-8"))
    comparisons = []
    for case in sample["cases"]:
        base, kd, rationale = REVIEWS[case["id"]]
        for condition, label in [("base_summary", base), ("kd_summary", kd)]:
            comparisons.append({"question_id": case["id"], "condition": condition,
                "local_judge_label": case[condition]["judge_label"], "assistant_review_label": label,
                "agrees": case[condition]["judge_label"] == label, "rationale": rationale})
    result = {"kind": "qualitative_assistant_review_not_independent_human_validation",
        "selection": sample["selection"], "questions": len(sample["cases"]), "judgments": len(comparisons),
        "agreements": sum(case["agrees"] for case in comparisons), "clear_disagreements": 2,
        "disagreement_question_ids": ["8ebdbe50", "gpt4_fe651585_abs"],
        "primary_local_scores_modified": False,
        "interpretation": "Two clear errors, including a confident false negative, show that synthetic sanity success does not validate real-benchmark judge accuracy. Do not treat the nominal bootstrap interval as covering grader error or extrapolate this small stratified audit into a correction of the full score.",
        "comparisons": comparisons}
    (RUN / "audit-review.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ["questions", "judgments", "agreements", "clear_disagreements", "primary_local_scores_modified"]}, indent=2))


if __name__ == "__main__":
    main()
