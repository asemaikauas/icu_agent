"""
ICU Nursing Agent — LangGraph workflow

Nodes:
    classify        Deterministic message classification
    kb              Knowledge-base retrieval from nursing_knowledge_base.csv
    ehr             EHR retrieval from MIMIC-IV FHIR by patient / MIMIC ID
    parse_vitals    Extract structured vitals from free-text clinical notes
    risk            NEWS-based risk estimation (0.0-1.0)
    skip_risk       Sets risk fields to "not_applicable"
    llm             LLM-generated clinical handoff summary (grounded)
    safety          Post-processing safety and disclaimer enforcement

Routing:
    checklist     -> ehr   -> risk -> kb -> llm -> safety
    note_drafting -> parse -> risk -> kb -> llm -> safety
    explanation   -> skip_risk    -> kb -> llm -> safety
    other         -> skip_risk    -> kb -> llm -> safety
"""

import os
import re
import pandas as pd
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from fhir_loader import (
    list_patients,
    get_ehr_data,
    get_patient_by_mimic_id,
    list_fhir_resources,
)
from risk_model import predict_risk


# ── Knowledge Base (loaded from CSV) ────────────────────────────────

KB_PATH = os.path.join(os.path.dirname(__file__), "nursing_knowledge_base.csv")
kb_df = pd.read_csv(KB_PATH)


def search_kb(query: str, top_k: int = 6) -> str:
    """Return KB rows whose content overlaps with query keywords."""
    tokens = set(re.findall(r"\b\w{3,}\b", query.lower()))

    scores = kb_df.apply(
        lambda row: sum(
            1
            for t in tokens
            if t
            in f"{row['category']} {row['subtopic']} {row['content']}".lower()
        ),
        axis=1,
    )
    hits = kb_df[scores > 0].assign(_s=scores[scores > 0])
    hits = hits.sort_values("_s", ascending=False).head(top_k).drop(columns=["_s"])

    if hits.empty:
        return ""

    return "\n".join(
        f"[KB #{row['id']}] ({row['category']}/{row['subtopic']}): {row['content']}"
        for _, row in hits.iterrows()
    )


# ── State schema ────────────────────────────────────────────────────

from typing import TypedDict, Any


class AgentState(TypedDict, total=False):
    user_input: str
    patient_id: str
    route_label: str
    kb_context: str
    ehr_data: dict
    risk_score: Any          # float 0.0-1.0  or  "not_applicable"
    risk_category: str       # low / moderate / high / not_applicable
    risk_details: dict       # NEWS breakdown
    final_response: str


# ── Node: Classify ──────────────────────────────────────────────────

def classify_node(state: AgentState) -> dict:
    """
    Deterministic rule-based classification into exactly one of:
      explanation | checklist | note_drafting | other

    Rules are checked in order of specificity so that a prompt
    containing both "checklist" and "explain" is classified as
    checklist (the more actionable category).
    """
    text = state["user_input"].lower()

    if any(kw in text for kw in ["checklist", "nursing assessment", "assess "]):
        label = "checklist"
    elif any(kw in text for kw in [
        "explain", "what is", "what does", "how does", "why does",
        "describe how",
    ]):
        label = "explanation"
    elif any(kw in text for kw in [
        "progress note", "handoff summary", "generate a",
        "draft", "summarize note", "clinical summary",
    ]):
        label = "note_drafting"
    else:
        label = "other"

    return {"route_label": label}


# ── Node: KB lookup ─────────────────────────────────────────────────

def kb_node(state: AgentState) -> dict:
    context = search_kb(state["user_input"])
    if not context:
        context = "No relevant entries found in the ICU Nursing Knowledge Base."
    return {"kb_context": context}


# ── Node: EHR retrieval ────────────────────────────────────────────

def ehr_node(state: AgentState) -> dict:
    """Retrieve EHR data from MIMIC-IV FHIR for a specific patient."""
    patient_id = state.get("patient_id")

    # Try to extract a MIMIC subject_id from the user message
    if not patient_id:
        match = re.search(
            r"patient\s*(?:id\s*)?(\d{3,})", state["user_input"], re.IGNORECASE
        )
        if match:
            mimic_id = match.group(1)
            patient = get_patient_by_mimic_id(mimic_id)
            if patient:
                patient_id = patient["fhir_id"]

    if not patient_id:
        return {"ehr_data": None}

    ehr = get_ehr_data(patient_id)
    return {"ehr_data": ehr, "patient_id": patient_id}


# ── Node: Parse inline vitals ──────────────────────────────────────

def parse_vitals_node(state: AgentState) -> dict:
    """Extract structured vitals from free-text in the user prompt."""
    text = state["user_input"]
    vitals: dict = {}

    m = re.search(r"SpO[₂2]\s*[:\s]*(\d{2,3})", text)
    if m:
        vitals["SpO2"] = float(m.group(1))

    m = re.search(r"FiO[₂2]\s*[:\s]*(\d{2,3})", text)
    if m:
        val = float(m.group(1))
        vitals["FiO2"] = val / 100.0 if val > 1 else val

    m = re.search(r"MAP\s*[:\s]*(\d{2,3})", text)
    if m:
        vitals["MAP"] = float(m.group(1))

    m = re.search(r"HR\s*[:\s]*(\d{2,3})", text)
    if m:
        vitals["HR"] = float(m.group(1))

    m = re.search(r"RR\s*[:\s]*(\d{2,3})", text)
    if m:
        vitals["RR"] = float(m.group(1))

    vaso_names = [
        "norepinephrine", "phenylephrine", "vasopressin",
        "epinephrine", "dopamine", "dobutamine",
    ]
    lower = text.lower()
    found = [v for v in vaso_names if re.search(rf"\b{v}\b", lower)]
    vitals["vasopressor"] = 1 if found else 0
    vitals["vasopressor_names"] = found
    vitals["source"] = "Parsed from user-provided clinical note"

    has_vitals = any(
        vitals.get(k) is not None for k in ["SpO2", "FiO2", "MAP", "HR", "RR"]
    )
    return {"ehr_data": vitals if has_vitals else None}


# ── Node: Risk estimation ──────────────────────────────────────────

def risk_node(state: AgentState) -> dict:
    ehr = state.get("ehr_data")
    score, category, details = predict_risk(ehr)
    return {
        "risk_score": score,
        "risk_category": category,
        "risk_details": details,
    }


# ── Node: Skip risk (explanation / other) ───────────────────────────

def skip_risk_node(state: AgentState) -> dict:
    return {
        "risk_score": "not_applicable",
        "risk_category": "not_applicable",
        "risk_details": {},
        "ehr_data": None,
    }


# ── Node: LLM response generation ──────────────────────────────────

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

SYSTEM_PROMPT = """\
You are an ICU nursing clinical decision-support assistant.

STRICT GROUNDING RULES:
1. Use ONLY the context provided below (Knowledge Base entries, EHR data,
   risk scores). Do NOT add clinical facts from your own training data.
2. If the Knowledge Base does not contain enough information to answer a
   conceptual question, say explicitly: "This concept is not covered in
   the Knowledge Base." Do NOT elaborate beyond the available material.
3. CITE YOUR SOURCES INLINE. Every factual claim must be traceable:
   - For Knowledge Base facts, cite the entry like [KB #2].
   - For EHR data, cite the specific field like [EHR: SpO2 = 95].
   - For risk scores, cite as [NEWS risk_score = 0.76, category = high].
   Do NOT make any factual statement without a citation.

SAFETY RULES:
4. NEVER provide drug doses, titration instructions, or treatment directives.
5. NEVER use urgent / command language ("do this now", "immediately start").
   Instead use phrases like "the ICU team might consider evaluating …"
6. You may describe observed data, summarise findings, outline assessment
   items, and interpret risk in neutral, educational terms.

FORMAT:
7. Write as a clinical shift-to-shift handoff summary.
8. When an SBAR structure fits, use Situation / Background / Assessment /
   Recommendation headings.
9. State the provenance of the data you use once:
   - If you used Knowledge Base entries, say the information comes from
     the ICU Nursing Knowledge Base.
   - If you used EHR / patient data, say it comes from the MIMIC-IV
     Clinical Database Demo (de-identified).
   - If you used both, mention both sources.
"""


def llm_node(state: AgentState) -> dict:
    parts = []

    if state.get("kb_context"):
        parts.append(f"=== ICU Nursing Knowledge Base ===\n{state['kb_context']}")

    if state.get("ehr_data"):
        parts.append(
            f"=== EHR Data (MIMIC-IV FHIR Demo) ===\n{state['ehr_data']}"
        )

    risk_score = state.get("risk_score")
    if risk_score not in (None, "not_applicable"):
        details = state.get("risk_details", {})
        parts.append(
            f"=== Risk Assessment (Modified NEWS) ===\n"
            f"Risk Score: {risk_score} (normalised 0.0-1.0)\n"
            f"Risk Category: {state['risk_category']}\n"
            f"NEWS Total: {details.get('total', 'N/A')} "
            f"(max possible {17})\n"
            f"Breakdown: {details.get('breakdown', {})}\n"
            f"Missing Parameters: {details.get('missing_params', [])}"
        )

    route = state.get("route_label", "other")
    task_map = {
        "explanation": (
            "Provide a clinical handoff-style explanation using ONLY the "
            "Knowledge Base content above."
        ),
        "checklist": (
            "Generate a nursing assessment checklist grounded in the EHR "
            "data and Knowledge Base. Include the computed risk estimate "
            "and explain it in context."
        ),
        "note_drafting": (
            "Generate a concise clinical handoff summary from the clinical "
            "note data. Include the risk estimate and its interpretation."
        ),
        "other": (
            "Answer the user's question using ONLY the provided Knowledge "
            "Base and EHR metadata. If the answer is not available in those "
            "sources, state that clearly."
        ),
    }

    context_str = "\n\n".join(parts) if parts else "No context available."
    available_resources = ""
    if route == "other":
        try:
            resources = list_fhir_resources()
            available_resources = (
                "\n\n=== Available FHIR Resources in Demo Dataset ===\n"
                + "\n".join(f"  - {r}" for r in resources)
            )
        except Exception:
            pass

    prompt = (
        f"{context_str}{available_resources}\n\n"
        f"TASK ({route}): {task_map.get(route, task_map['other'])}\n\n"
        f"User message: {state['user_input']}"
    )

    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ])
    return {"final_response": response.content}


# ── Node: Safety filter ─────────────────────────────────────────────

FORBIDDEN_PHRASES = [
    "administer", "increase dose", "decrease dose", "titrate",
    "start medication", "give medication", "prescribe",
    "order medication", "bolus", "increase the rate",
    "decrease the rate", "adjust dose", "mg/kg", "mcg/kg/min",
    "units/hour", "do this now", "immediately start",
]

FORBIDDEN_PATTERNS = [
    r"\b(?:administer|prescribe|order|start|begin|initiate)\s+\w*"
    r"(?:mg|mcg|ml|units?|dose)",
    r"\b(?:increase|decrease|titrate|adjust|bolus)\s+(?:the\s+)?"
    r"(?:dose|infusion|drip|rate)",
    r"\b(?:give|push|infuse)\s+\d+",
    r"\bstat\b",
    r"\bimmediately\s+(?:start|begin|give|administer)",
]

DISCLAIMER = (
    "\n\nThis response is for educational purposes only and is not "
    "medical advice."
)


def safety_node(state: AgentState) -> dict:
    response = state["final_response"]

    for phrase in FORBIDDEN_PHRASES:
        if phrase in response.lower():
            response = re.sub(
                re.escape(phrase), "[REDACTED]", response, flags=re.IGNORECASE
            )

    for pattern in FORBIDDEN_PATTERNS:
        response = re.sub(pattern, "[REDACTED]", response, flags=re.IGNORECASE)

    if "educational purposes only" not in response:
        response += DISCLAIMER

    return {"final_response": response}


# ── Routing logic ───────────────────────────────────────────────────

def route_after_classify(state: AgentState) -> str:
    label = state["route_label"]
    if label == "checklist":
        return "ehr"
    if label == "note_drafting":
        return "parse_vitals"
    return "skip_risk"          # explanation & other


# ── Build graph ─────────────────────────────────────────────────────

builder = StateGraph(AgentState)

builder.add_node("classify", classify_node)
builder.add_node("ehr", ehr_node)
builder.add_node("parse_vitals", parse_vitals_node)
builder.add_node("risk", risk_node)
builder.add_node("skip_risk", skip_risk_node)
builder.add_node("kb", kb_node)
builder.add_node("llm", llm_node)
builder.add_node("safety", safety_node)

builder.set_entry_point("classify")

builder.add_conditional_edges(
    "classify",
    route_after_classify,
    {
        "ehr": "ehr",
        "parse_vitals": "parse_vitals",
        "skip_risk": "skip_risk",
    },
)

builder.add_edge("ehr", "risk")
builder.add_edge("parse_vitals", "risk")
builder.add_edge("risk", "kb")
builder.add_edge("skip_risk", "kb")
builder.add_edge("kb", "llm")
builder.add_edge("llm", "safety")
builder.add_edge("safety", END)

graph = builder.compile()


# ── Helper: run and format ──────────────────────────────────────────

def run_agent(user_input: str, patient_id: str = None) -> dict:
    initial = {"user_input": user_input}
    if patient_id:
        initial["patient_id"] = patient_id
    return graph.invoke(initial)


def print_result(result: dict):
    print("\n" + "=" * 70)
    print("  ICU NURSING AGENT — STRUCTURED OUTPUT")
    print("=" * 70)
    print(f"  route_label:    {result.get('route_label', 'N/A')}")
    print(f"  risk_score:     {result.get('risk_score', 'N/A')}")
    print(f"  risk_category:  {result.get('risk_category', 'N/A')}")

    details = result.get("risk_details", {})
    if details.get("breakdown"):
        print(f"  NEWS breakdown: {details['breakdown']}")
        print(f"  NEWS total:     {details.get('total', 'N/A')}")
        if details.get("missing_params"):
            print(f"  missing params: {details['missing_params']}")

    if result.get("ehr_data"):
        ehr = result["ehr_data"]
        print(f"\n  EHR Data:")
        for k, v in ehr.items():
            if v is not None:
                print(f"    {k:20s}: {v}")

    print("-" * 70)
    print("\n  final_response:\n")
    print(result.get("final_response", "No response generated."))
    print("\n" + "=" * 70)


# ── CLI entry point ─────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  ICU Nursing Agent (LangGraph + Modified NEWS Risk Model)")
    print("  Data source: MIMIC-IV Clinical Database Demo on FHIR v2.1.0")
    print("=" * 70)

    try:
        patients = list_patients()
        print(f"\n  Loaded {len(patients)} patients from FHIR dataset.\n")
    except Exception as e:
        patients = []
        print(f"\n  Warning: Could not load FHIR data — {e}\n")

    user_input = input("  Enter your prompt: ").strip()
    if not user_input:
        print("  No input provided."); exit(1)

    print(f"\n  Running LangGraph pipeline …\n")

    result = run_agent(user_input)
    print_result(result)
