"""Synthetic document-chunk generator.

We generate ~5,000 text chunks balanced across four document TYPES
(PAST_STUDY, STANDARD, NORM, BEST_PRACTICE) and spread across five
domains (finance, banking, tech, AI, SaaS-in-those-fields).

The point of the generator is to make the four categories distinguishable
by **style**, not by domain vocabulary: a paper about AI in banking, an
ISO standard about AI in banking, an EU directive about AI in banking and
a vendor white paper about AI in banking should all use the same nouns
("KYC", "model", "data pipeline") but be obviously different documents.

Categories are loaded from ``app/categories.yaml`` — never hardcoded
here in business logic. (The phrase banks below are keyed by category
*name* but are pure training data, not policy; if a new category is added
to the YAML, the generator will warn and skip it rather than guess.)

Output: ``data/raw/documents.csv`` with columns ``text, category, domain``.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
from faker import Faker

# Make `app` importable when running as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_catalog  # noqa: E402


SEED = 42
random.seed(SEED)
fake = Faker()
Faker.seed(SEED)


# ---------------------------------------------------------------------------
# Domain vocabulary — shared across categories so the model must learn STYLE.
# ---------------------------------------------------------------------------

DOMAINS: Dict[str, Dict[str, List[str]]] = {
    "finance": {
        "nouns": [
            "portfolio", "risk-weighted asset", "derivative", "liquidity buffer",
            "yield curve", "credit spread", "VaR model", "stress-test scenario",
            "hedging strategy", "counterparty exposure", "structured product",
            "market microstructure", "FX exposure", "interest-rate swap",
        ],
        "verbs": [
            "hedge", "rebalance", "model", "discount", "mark-to-market",
            "stress-test", "settle", "reconcile",
        ],
        "actors": [
            "the trading desk", "the risk committee", "the CFO", "the buy-side analyst",
            "portfolio managers", "the treasury function",
        ],
    },
    "banking": {
        "nouns": [
            "KYC procedure", "AML control", "capital adequacy ratio",
            "core banking platform", "retail banking channel", "loan origination workflow",
            "Tier-1 capital", "transaction monitoring rule", "PEP screening",
            "correspondent banking relationship", "current account",
        ],
        "verbs": [
            "onboard", "screen", "decision", "reconcile", "remediate", "report",
            "supervise", "stress-test",
        ],
        "actors": [
            "the compliance officer", "the branch network", "the AML team",
            "the bank's risk function", "the supervisory authority",
        ],
    },
    "tech": {
        "nouns": [
            "microservice", "observability stack", "CI/CD pipeline",
            "infrastructure-as-code module", "container orchestrator",
            "service mesh", "feature flag", "API gateway", "event bus",
            "blue-green deployment", "service-level objective",
        ],
        "verbs": [
            "deploy", "scale", "monitor", "instrument", "refactor", "containerise",
            "roll out", "roll back",
        ],
        "actors": [
            "the platform team", "the SRE on-call", "the engineering org",
            "the DevOps guild", "the architecture board",
        ],
    },
    "ai": {
        "nouns": [
            "foundation model", "embedding space", "RAG pipeline",
            "hallucination rate", "fine-tuning dataset", "prompt template",
            "MLOps platform", "feature store", "vector index", "evaluation harness",
            "guardrail policy", "model card",
        ],
        "verbs": [
            "fine-tune", "evaluate", "distill", "quantise", "retrieve", "rerank",
            "ground", "monitor for drift",
        ],
        "actors": [
            "the ML team", "the model-risk function", "the data scientist",
            "the MLOps squad", "the AI governance committee",
        ],
    },
    "saas": {
        "nouns": [
            "multi-tenant architecture", "SOC 2 control", "subscription tier",
            "API rate limit", "ARR cohort", "MRR expansion", "tenant isolation boundary",
            "white-label deployment", "usage-based pricing meter", "customer success motion",
        ],
        "verbs": [
            "onboard", "churn", "upsell", "isolate", "meter", "provision", "throttle",
        ],
        "actors": [
            "the SaaS vendor", "the customer success team", "the platform PM",
            "the GTM org", "the finance ops team",
        ],
    },
}


# ---------------------------------------------------------------------------
# Style banks — these are what the model is supposed to LEARN.
# Each bank contributes openers, mid-sentences and closers in the voice of
# that document type. Domain nouns/verbs are interleaved at fill time.
# ---------------------------------------------------------------------------

PAST_STUDY_OPENERS = [
    "This study investigates the impact of {noun} on {actor} in the {domain} sector.",
    "Prior literature has documented mixed evidence regarding {noun}; we revisit this question.",
    "The objective of this paper is to characterise how {actor} {verb} {noun} under stress conditions.",
    "We present a retrospective analysis of {n} {noun}s collected between {y1} and {y2}.",
    "Recent research [Smith, {y2}] suggests that {noun} significantly affects outcomes; our findings refine that claim.",
    "Building on the work of [Khan et al., {y1}], we examined the relationship between {noun} and {noun2}.",
    "This case study describes a {domain} firm that adopted a novel approach to {noun} between {y1} and {y2}.",
]

PAST_STUDY_MIDS = [
    "Our methodology combined a longitudinal observational design with a quasi-experimental control group (n={n}).",
    "Data were collected from {actor} across {n} institutions; the resulting dataset was deduplicated and normalised.",
    "We tested the hypothesis that {noun} predicts {noun2} using OLS regression and a difference-in-differences estimator.",
    "Limitations include the relatively small sample (n={n}) and the absence of a fully randomised control arm.",
    "Results indicate a statistically significant effect (p < 0.0{n2}) for the treated group versus controls.",
    "Robustness checks were performed by varying the bandwidth and re-estimating the model on bootstrap resamples.",
    "Findings are consistent with the framework proposed in [{author}, {y2}], though the magnitude of the effect is smaller.",
    "We discuss three competing explanations for the observed pattern and assess each against the available evidence.",
    "The discussion section reflects on threats to external validity and outlines avenues for future research.",
]

PAST_STUDY_CLOSERS = [
    "Future work should replicate these results on a broader, multi-country sample.",
    "We thank {actor} for granting access to anonymised data, and acknowledge funding from the research grant referenced in the appendix.",
    "References: [Smith, {y2}]; [Khan et al., {y1}]; [Rossi & Lee, {y2}].",
    "In conclusion, the evidence weakly supports the hypothesis that {noun} causally influences {noun2}.",
]

STANDARD_OPENERS = [
    "1. Scope. This standard specifies requirements for {noun} as used by {actor} in the {domain} domain.",
    "Foreword. This document was prepared by Technical Committee TC-{n2} of {body}.",
    "Introduction. This International Standard establishes a common framework for {noun}.",
    "2. Normative references. The following referenced documents are indispensable for the application of this document.",
    "3. Terms and definitions. For the purposes of this document, the following terms and definitions apply.",
]

STANDARD_MIDS = [
    "4.{n2}.{n3} Requirements. The system SHALL provide a documented procedure to {verb} {noun}.",
    "4.{n2}.{n3} The implementer SHALL ensure that every {noun} is logged, traceable, and retained for at least {n} months.",
    "5.{n2} Conformance. An implementation MAY claim conformance with this part of {body} only when all SHALL clauses are satisfied.",
    "5.{n2} The {actor} SHALL maintain records demonstrating that {noun} has been reviewed at planned intervals.",
    "Note {n2}: This requirement is consistent with clause {n}.{n2} of {body} and with the principles set out in {ref_body}.",
    "Annex A (normative). The procedure described in clause 4.{n2} SHALL be applied without modification.",
    "Annex B (informative). Guidance for the application of clause 4.{n2}.{n3} is provided below.",
    "6.{n2} Verification. Conformance to clause 4.{n2} SHALL be demonstrated by inspection or by test, as defined in 6.{n3}.",
]

STANDARD_CLOSERS = [
    "Bibliography. {body}; {ref_body}; ISO/IEC Directives, Part 2.",
    "Annex Z (informative). This standard is intended to be used alongside {ref_body} and does not supersede any national law.",
    "End of normative text. Editorial corrections may be issued as a technical corrigendum.",
]

NORM_OPENERS = [
    "Article {n2}. Subject matter and scope. The present Regulation lays down requirements for {noun} in the {domain} sector.",
    "Whereas (Recital {n}). It is necessary, pursuant to {ref_body}, to strengthen oversight of {noun} by {actor}.",
    "Article {n2}. Definitions. For the purposes of this Directive, '{noun}' means any practice by which {actor} {verb}s {noun2}.",
    "Title I — General provisions. This Directive establishes harmonised rules applicable to {actor} operating in the Union.",
    "Section {n}. The competent authority shall be empowered to require {actor} to {verb} {noun} without undue delay.",
]

NORM_MIDS = [
    "Article {n2}.{n3}. {actor} shall be required to {verb} {noun} in accordance with the technical standards adopted by {ref_body}.",
    "Article {n2}. Non-compliance with paragraph {n3} shall result in administrative sanctions of up to EUR {n}00 000 or {n2} % of total annual turnover, whichever is higher.",
    "Article {n2}. The competent authority shall, by {y2}, publish guidelines on the application of paragraphs 1 to {n3}.",
    "Recital {n}. In order to ensure a level playing field, this Directive shall apply without prejudice to {ref_body}.",
    "Article {n2}. {actor} shall maintain effective arrangements to identify, prevent and disclose any {noun} that may give rise to non-compliance.",
    "Article {n2}. By way of derogation from paragraph {n3}, the competent authority may grant a transitional period not exceeding {n} months.",
    "Article {n2}. Member States shall notify the Commission of the measures adopted to transpose this Directive by {y2}.",
]

NORM_CLOSERS = [
    "Done at Brussels, {y2}. For the European Parliament, the President; For the Council, the President.",
    "This Regulation shall enter into force on the twentieth day following that of its publication in the Official Journal of the European Union.",
    "This Directive is addressed to the Member States in accordance with the Treaties.",
]

BEST_PRACTICE_OPENERS = [
    "We recommend that {actor} adopt the following pattern when working with {noun} in {domain} environments.",
    "In our experience working with dozens of {domain} teams, the highest-performing organisations treat {noun} as a first-class concern.",
    "This playbook captures lessons learned from {n}+ engagements where {actor} struggled to {verb} {noun} at scale.",
    "A common anti-pattern is to treat {noun} as an afterthought; mature teams instead build it into the operating model from day one.",
    "This white paper sets out a maturity model for {noun} aimed at {actor} who already operate at production scale.",
]

BEST_PRACTICE_MIDS = [
    "Level 1 — Ad hoc. Teams react to {noun} incidents case by case; root-cause analysis is informal.",
    "Level 2 — Repeatable. {actor} establish a written runbook for {noun} and assign clear ownership.",
    "Level 3 — Measured. The organisation tracks {n} leading indicators of {noun} health and reviews them in monthly business reviews.",
    "Level 4 — Optimising. {actor} invest in automation so that {verb}ing {noun} becomes a self-service capability.",
    "Tip: when introducing {noun}, start with a thin slice — one team, one product line — and expand only once the pattern is proven.",
    "Watch-out: do not conflate {noun} with {noun2}; we have repeatedly seen this confusion derail otherwise solid programmes.",
    "Checklist: (a) document the current state, (b) align on the target operating model, (c) pilot with {actor}, (d) measure and iterate.",
    "Frameworks worth considering include {framework}; pick one and stick with it — switching mid-flight is costly.",
]

BEST_PRACTICE_CLOSERS = [
    "Bottom line: investing in {noun} pays back within ~{n} months for most {domain} teams we have advised.",
    "If you are starting from zero, prioritise the basics — naming conventions, ownership, and a single source of truth for {noun}.",
    "About the author: this guidance is based on direct experience advising {actor} across the {domain} industry.",
]


CATEGORY_BANKS = {
    "PAST_STUDY": (PAST_STUDY_OPENERS, PAST_STUDY_MIDS, PAST_STUDY_CLOSERS),
    "STANDARD": (STANDARD_OPENERS, STANDARD_MIDS, STANDARD_CLOSERS),
    "NORM": (NORM_OPENERS, NORM_MIDS, NORM_CLOSERS),
    "BEST_PRACTICE": (BEST_PRACTICE_OPENERS, BEST_PRACTICE_MIDS, BEST_PRACTICE_CLOSERS),
}


# ---------------------------------------------------------------------------
# Vocab specific to two of the four categories (proper nouns that REALLY do
# act as strong stylistic markers — bodies for STANDARD, regulators for NORM).
# ---------------------------------------------------------------------------

STANDARD_BODIES = [
    "ISO/IEC", "ISO", "IEEE", "NIST", "IFRS", "the Basel Committee on Banking Supervision",
    "PCI Security Standards Council", "ETSI", "ANSI",
]
STANDARD_REF_BODIES = [
    "ISO 27001", "ISO/IEC 27701", "IEEE 2675", "NIST SP 800-53", "IFRS 9",
    "Basel III", "PCI-DSS v4.0", "ISO 31000",
]

NORM_REF_BODIES = [
    "Regulation (EU) 2016/679 (GDPR)", "Regulation (EU) 2022/2554 (DORA)",
    "Regulation (EU) 2023/1114 (MiCA)", "Regulation (EU) 2024/1689 (AI Act)",
    "Directive 2013/36/EU (CRD IV)", "Directive (EU) 2015/849 (AMLD)",
    "EBA Guidelines EBA/GL/2021/05", "ECB Guide on internal models",
    "SEC Rule 17a-4", "FINMA Circular 2018/3",
]

BEST_PRACTICE_FRAMEWORKS = [
    "OWASP ASVS", "the Cloud Native Computing Foundation landscape",
    "the MLOps maturity model from Google Cloud", "the Well-Architected Framework",
    "the DORA metrics", "the SaaS Capital Index playbook",
    "the Stripe payments hardening guide",
]


# ---------------------------------------------------------------------------
# Fill helpers.
# ---------------------------------------------------------------------------

def _pick(seq: List[str]) -> str:
    return random.choice(seq)


def _fill(template: str, domain: str, category: str) -> str:
    d = DOMAINS[domain]
    return template.format(
        noun=_pick(d["nouns"]),
        noun2=_pick(d["nouns"]),
        verb=_pick(d["verbs"]),
        actor=_pick(d["actors"]),
        domain=domain.upper() if domain == "ai" else domain,
        n=random.randint(3, 250),
        n2=random.randint(1, 9),
        n3=random.randint(1, 9),
        y1=random.randint(2015, 2020),
        y2=random.randint(2021, 2026),
        author=fake.last_name(),
        body=_pick(STANDARD_BODIES),
        ref_body=(
            _pick(STANDARD_REF_BODIES) if category == "STANDARD"
            else _pick(NORM_REF_BODIES)
        ),
        framework=_pick(BEST_PRACTICE_FRAMEWORKS),
    )


def _inject_noise(text: str) -> str:
    """Light, realistic noise: occasional typos, mixed case, stray refs."""
    if random.random() < 0.15:
        # Drop a single character somewhere in the text (typo).
        i = random.randint(10, max(11, len(text) - 10))
        text = text[:i] + text[i + 1 :]
    if random.random() < 0.10:
        # Random uppercase sentence — mimic shouty heading.
        parts = text.split(". ")
        if len(parts) > 2:
            j = random.randint(1, len(parts) - 1)
            parts[j] = parts[j].upper()
            text = ". ".join(parts)
    if random.random() < 0.20:
        # Tack a plausible reference / table marker on the end.
        text += f"  (Table {random.randint(1, 9)}.{random.randint(1, 9)})"
    return text


def make_chunk(category: str, domain: str) -> str:
    """Compose a single chunk of 100–600 words in the right voice."""
    openers, mids, closers = CATEGORY_BANKS[category]
    target_words = random.randint(100, 600)
    parts: List[str] = [_fill(_pick(openers), domain, category)]
    while sum(len(p.split()) for p in parts) < target_words - 30:
        parts.append(_fill(_pick(mids), domain, category))
    parts.append(_fill(_pick(closers), domain, category))
    text = " ".join(parts)
    return _inject_noise(text)


# ---------------------------------------------------------------------------
# CLI entry point.
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=1300,
                        help="Number of chunks to generate per category.")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "documents.csv",
    )
    args = parser.parse_args()

    catalog = load_catalog()
    domains = list(DOMAINS.keys())

    rows: List[Dict[str, str]] = []
    skipped: List[str] = []
    for cat in catalog.categories:
        if cat.name not in CATEGORY_BANKS:
            skipped.append(cat.name)
            continue
        for i in range(args.per_class):
            domain = domains[i % len(domains)]  # round-robin → balanced domain
            rows.append({
                "text": make_chunk(cat.name, domain),
                "category": cat.name,
                "domain": domain,
            })

    if skipped:
        print(
            f"WARNING: no style bank for {skipped} — add templates to "
            "ml/generate_data.py before training on these categories.",
            file=sys.stderr,
        )

    random.shuffle(rows)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Wrote {len(df)} rows to {args.out}")
    print("\nClass distribution:")
    print(df["category"].value_counts().to_string())
    print("\nDomain distribution:")
    print(df["domain"].value_counts().to_string())
    print("\nText length (words) summary:")
    print(df["text"].str.split().str.len().describe().round(1).to_string())


if __name__ == "__main__":
    main()
