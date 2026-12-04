"""Structural checks only: quoted text is not proof of claim entailment."""

from .data import validate_record


def structural_grounding_report(row: dict, prediction: dict) -> dict:
    validate_record(row)
    errors = []
    if not isinstance(prediction, dict) or set(prediction) != {"abstain", "claims"}:
        return {"valid": False, "errors": ["Expected exactly abstain and claims"],
                "semantic_support": "not_evaluated"}
    abstain, claims = prediction["abstain"], prediction["claims"]
    if type(abstain) is not bool or not isinstance(claims, list):
        return {"valid": False, "errors": ["Invalid abstain/claims types"],
                "semantic_support": "not_evaluated"}
    if abstain and claims:
        errors.append("Abstention must have no claims")
    if not abstain and not claims:
        errors.append("Non-abstention must have at least one claim")
    docs = {doc["doc_id"]: doc["text"] for doc in row["documents"]}
    citation_count = 0
    valid_citations = 0
    words = 0
    for index, claim in enumerate(claims):
        if not isinstance(claim, dict) or set(claim) != {"text", "citations"}:
            errors.append(f"Claim {index}: expected text and citations")
            continue
        text, citations = claim["text"], claim["citations"]
        if not isinstance(text, str) or not text.strip():
            errors.append(f"Claim {index}: empty text")
        else:
            words += len(text.split())
        if not isinstance(citations, list) or not citations:
            errors.append(f"Claim {index}: missing citations")
            continue
        for citation in citations:
            citation_count += 1
            if not isinstance(citation, dict) or set(citation) != {"doc_id", "start", "end", "quote"}:
                errors.append(f"Claim {index}: malformed citation")
                continue
            doc_id, start, end, quote = (citation[k] for k in ("doc_id", "start", "end", "quote"))
            if not isinstance(doc_id, str) or doc_id not in docs:
                errors.append(f"Claim {index}: unknown document")
                continue
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(docs[doc_id]):
                errors.append(f"Claim {index}: invalid citation range")
                continue
            if not isinstance(quote, str) or quote != docs[doc_id][start:end]:
                errors.append(f"Claim {index}: quote mismatch")
                continue
            valid_citations += 1
    return {"valid": not errors, "errors": errors, "claims": len(claims),
            "citations": citation_count, "exact_quote_citations": valid_citations,
            "summary_words": words, "semantic_support": "not_evaluated"}
