"""Replay the arnica mix-up offline with two fictional studies and fixed scores.

From the repository root: PYTHONPATH=src python3 tests/test_source_check.py
"""

from supplements_rag import bm25, extract

QUESTION = "Is arnica effective for stiffness?"
ARNICA = {
    "chunk_id": "A",
    "pmid": "A",
    "title": "Arnica trial",
    "text": "The trial measured joint stiffness in participants who received arnica.",
}
OTHER = {
    "chunk_id": "B",
    "pmid": "B",
    "title": "Artemisia annua trial",
    "text": "The trial measured joint stiffness in participants who received Artemisia annua.",
}


def quoted_sources(sources, *, check=True, other_score=0.1):
    def fixed_scores(text, questions, **_):
        # The source check asks about the substance (ev) and condition (cond)
        # together. Keep relevance, condition and all sentence scores high.
        scores = {name: {"noul": 0.9} for name in questions}
        if "cond" in questions and OTHER["title"] in text:
            scores["ev"]["noul"] = other_score
        return scores

    index = bm25.build_index(sources) if check else None
    claims, _ = extract.claims(QUESTION, sources, index, ask_fn=fixed_scores)
    return sorted(source for claim in claims for source in claim["ids"])


def test_source_check():
    # Both sentences must be eligible before testing the effect of the check.
    both = [ARNICA, OTHER]
    cases = [
        ("Check off", quoted_sources(both, check=False), ["A", "B"]),
        ("Mismatch detected", quoted_sources(both), ["A"]),
        ("Mismatch missed", quoted_sources(both, other_score=0.9), ["A", "B"]),
        ("Only the wrong study available", quoted_sources([OTHER]), []),
    ]
    for label, actual, expected in cases:
        print(f"{label}: {', '.join(actual) or 'none'}")
        assert actual == expected, label


if __name__ == "__main__":
    print("Fictional sources: A = arnica, B = Artemisia annua. Scores are simulated.")
    test_source_check()
