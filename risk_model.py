"""
Modified NEWS (National Early Warning Score) adapted for the vitals
available in the MIMIC-IV FHIR demo dataset.

Standard NEWS2 parameters scored:
    - Respiratory Rate  (RR)
    - SpO2
    - Supplemental oxygen  (derived from FiO2 > 0.21)
    - Heart Rate  (HR)

Adaptations:
    - MAP is used in place of systolic BP (different thresholds).
    - Vasopressor use adds 3 points (strong instability signal).
    - Temperature and consciousness level are unavailable in the
      charted vitals; they are noted as missing but do not block
      scoring.

The raw NEWS integer total is normalised to a 0.0-1.0 risk_score
and mapped to a risk_category using fixed thresholds:
    0.00-0.33  ->  low
    0.34-0.66  ->  moderate
    0.67-1.00  ->  high
"""

# Maximum possible NEWS total with the parameters we score:
#   RR(3) + SpO2(3) + supplemental_O2(2) + MAP(3) + HR(3) + vasopressor(3)
MAX_NEWS_SCORE = 17


# ── individual parameter scoring tables ────────────────────────────

def _score_rr(rr: float) -> int:
    if rr <= 8:
        return 3
    if rr <= 11:
        return 1
    if rr <= 20:
        return 0
    if rr <= 24:
        return 2
    return 3


def _score_spo2(spo2: float) -> int:
    """NEWS2 Scale 1 (no known hypercapnic respiratory failure)."""
    if spo2 <= 91:
        return 3
    if spo2 <= 93:
        return 2
    if spo2 <= 95:
        return 1
    return 0


def _score_supplemental_o2(fio2: float) -> int:
    """FiO2 > 0.21 implies supplemental oxygen is in use."""
    return 2 if fio2 > 0.21 else 0


def _score_map(mean_ap: float) -> int:
    """Adapted from NEWS2 systolic-BP bands using MAP thresholds."""
    if mean_ap <= 60:
        return 3
    if mean_ap <= 65:
        return 2
    if mean_ap <= 70:
        return 1
    if mean_ap <= 105:
        return 0
    return 3


def _score_hr(hr: float) -> int:
    if hr <= 40:
        return 3
    if hr <= 50:
        return 1
    if hr <= 90:
        return 0
    if hr <= 110:
        return 1
    if hr <= 130:
        return 2
    return 3


def _score_vasopressor(on_vasopressor: int) -> int:
    return 3 if on_vasopressor else 0


# ── aggregate scoring ──────────────────────────────────────────────

def compute_news(ehr: dict) -> dict:
    """
    Compute the modified NEWS from an EHR dict produced by
    ``fhir_loader.get_ehr_data()`` or parsed from inline clinical text.

    Returns a dict with per-parameter scores, the aggregate total,
    a list of parameters that could not be scored, and the risk
    category.
    """
    breakdown = {}
    missing = []

    if ehr.get("RR") is not None:
        breakdown["RR"] = _score_rr(ehr["RR"])
    else:
        missing.append("RR")

    if ehr.get("SpO2") is not None:
        breakdown["SpO2"] = _score_spo2(ehr["SpO2"])
    else:
        missing.append("SpO2")

    if ehr.get("FiO2") is not None:
        breakdown["supplemental_O2"] = _score_supplemental_o2(ehr["FiO2"])
    else:
        missing.append("FiO2")

    if ehr.get("MAP") is not None:
        breakdown["MAP"] = _score_map(ehr["MAP"])
    else:
        missing.append("MAP")

    if ehr.get("HR") is not None:
        breakdown["HR"] = _score_hr(ehr["HR"])
    else:
        missing.append("HR")

    breakdown["vasopressor"] = _score_vasopressor(ehr.get("vasopressor", 0))

    total = sum(breakdown.values())

    return {
        "total": total,
        "breakdown": breakdown,
        "missing_params": missing,
    }


# ── public API ─────────────────────────────────────────────────────

def predict_risk(ehr_features: dict) -> tuple:
    """
    Parameters
    ----------
    ehr_features : dict
        Output of ``fhir_loader.get_ehr_data()`` or a dict parsed from
        inline clinical text with keys like SpO2, FiO2, MAP, HR, etc.

    Returns
    -------
    (risk_score, risk_category, details)

    risk_score : float (0.0-1.0) or str "not_applicable"
    risk_category : str  "low" | "moderate" | "high" | "not_applicable"
    details : dict  NEWS breakdown (empty when not_applicable)
    """
    if ehr_features is None:
        return "not_applicable", "not_applicable", {}

    scorable = ["RR", "SpO2", "FiO2", "MAP", "HR"]
    if all(ehr_features.get(k) is None for k in scorable):
        return "not_applicable", "not_applicable", {}

    result = compute_news(ehr_features)
    total = result["total"]

    risk_score = round(min(total / MAX_NEWS_SCORE, 1.0), 2)

    if risk_score <= 0.33:
        risk_category = "low"
    elif risk_score <= 0.66:
        risk_category = "moderate"
    else:
        risk_category = "high"

    return risk_score, risk_category, result
