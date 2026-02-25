"""
Loads ICU-relevant patient data from the MIMIC-IV Clinical Database Demo
on FHIR (v2.1.0) ndjson.gz files.

All ndjson.gz files are scanned once on first use and indexed in memory
so that per-patient lookups are fast.
"""

import gzip
import json
import os
from typing import Optional


FHIR_DIR = os.environ.get(
    "FHIR_DIR",
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "Downloads",
        "mimic-iv-clinical-database-demo-on-fhir-2.1.0",
        "fhir",
    ),
)

VITAL_CODES = {
    "220277": "SpO2",       # O2 saturation pulseoxymetry  (%)
    "223835": "FiO2",       # Inspired O2 Fraction          (% in FHIR)
    "220052": "MAP",        # Arterial Blood Pressure mean  (mmHg)
    "220045": "HR",         # Heart Rate                    (bpm)
    "220210": "RR",         # Respiratory Rate              (breaths/min)
    "220339": "PEEP",       # PEEP set                      (cmH2O)
}

VASOPRESSOR_CODES = {
    "221906": "Norepinephrine",
    "221749": "Phenylephrine",
    "222315": "Vasopressin",
    "221289": "Epinephrine",
    "221662": "Dopamine",
    "221653": "Dobutamine",
}


# ── file helpers ───────────────────────────────────────────────────

def _iter_ndjson_gz(filepath):
    with gzip.open(filepath, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _resolve(fhir_dir: Optional[str] = None) -> str:
    return os.path.normpath(fhir_dir or FHIR_DIR)


# ── lazy in-memory index ───────────────────────────────────────────

class FHIRIndex:
    """
    Singleton-style index that reads each ndjson.gz file at most once
    and stores per-patient data in dicts for O(1) lookup.
    """

    def __init__(self, fhir_dir: Optional[str] = None):
        self.fhir_dir = _resolve(fhir_dir)
        self._patients: Optional[list[dict]] = None
        self._vitals: Optional[dict[str, dict[str, tuple[str, float]]]] = None
        self._vasopressors: Optional[dict[str, set[str]]] = None

    # ── patients ─────────────────────────────────────────────────

    def patients(self) -> list[dict]:
        if self._patients is None:
            self._patients = []
            path = os.path.join(self.fhir_dir, "MimicPatient.ndjson.gz")
            for rec in _iter_ndjson_gz(path):
                mimic_id = next(
                    (i["value"] for i in rec.get("identifier", [])
                     if "patient" in i.get("system", "")),
                    None,
                )
                self._patients.append({
                    "fhir_id": rec["id"],
                    "mimic_id": mimic_id,
                    "gender": rec.get("gender"),
                    "name": rec.get("name", [{}])[0].get("family", "Unknown"),
                })
        return self._patients

    # ── vitals index ─────────────────────────────────────────────

    def _build_vitals(self):
        if self._vitals is not None:
            return
        self._vitals = {}
        path = os.path.join(self.fhir_dir, "MimicObservationChartevents.ndjson.gz")
        for rec in _iter_ndjson_gz(path):
            code = rec.get("code", {}).get("coding", [{}])[0].get("code", "")
            if code not in VITAL_CODES:
                continue
            value = rec.get("valueQuantity", {}).get("value")
            if value is None:
                continue
            pid = rec.get("subject", {}).get("reference", "").removeprefix("Patient/")
            dt = rec.get("effectiveDateTime", "")
            name = VITAL_CODES[code]

            bucket = self._vitals.setdefault(pid, {})
            if name not in bucket or dt > bucket[name][0]:
                bucket[name] = (dt, value)

    def vitals_for(self, patient_fhir_id: str) -> dict:
        self._build_vitals()
        raw = self._vitals.get(patient_fhir_id, {})
        result = {name: val for name, (_, val) in raw.items()}
        if "FiO2" in result and result["FiO2"] > 1:
            result["FiO2"] = round(result["FiO2"] / 100.0, 2)
        return result

    # ── vasopressor index ────────────────────────────────────────

    def _build_vasopressors(self):
        if self._vasopressors is not None:
            return
        self._vasopressors = {}
        path = os.path.join(self.fhir_dir, "MimicMedicationAdministrationICU.ndjson.gz")
        for rec in _iter_ndjson_gz(path):
            pid = rec.get("subject", {}).get("reference", "").removeprefix("Patient/")
            for coding in rec.get("medicationCodeableConcept", {}).get("coding", []):
                if coding.get("code", "") in VASOPRESSOR_CODES:
                    self._vasopressors.setdefault(pid, set()).add(
                        coding.get("display", "Unknown")
                    )

    def vasopressors_for(self, patient_fhir_id: str) -> dict:
        self._build_vasopressors()
        found = self._vasopressors.get(patient_fhir_id, set())
        return {
            "on_vasopressor": 1 if found else 0,
            "vasopressor_names": sorted(found),
        }


# ── module-level default index ─────────────────────────────────────

_default_index: Optional[FHIRIndex] = None


def _get_index(fhir_dir: Optional[str] = None) -> FHIRIndex:
    global _default_index
    resolved = _resolve(fhir_dir)
    if _default_index is None or _default_index.fhir_dir != resolved:
        _default_index = FHIRIndex(resolved)
    return _default_index


# ── public API (same signatures as before) ─────────────────────────

def list_patients(fhir_dir: Optional[str] = None) -> list[dict]:
    return _get_index(fhir_dir).patients()


def get_patient_vitals(patient_fhir_id: str, fhir_dir: Optional[str] = None) -> dict:
    return _get_index(fhir_dir).vitals_for(patient_fhir_id)


def check_vasopressor(patient_fhir_id: str, fhir_dir: Optional[str] = None) -> dict:
    return _get_index(fhir_dir).vasopressors_for(patient_fhir_id)


def get_ehr_data(patient_fhir_id: str, fhir_dir: Optional[str] = None) -> dict:
    """
    Build a flat dict with fields the risk model and LLM node expect:
        SpO2, FiO2, MAP, HR, vasopressor (0/1)
    plus extras: vasopressor_names, RR, PEEP.
    """
    idx = _get_index(fhir_dir)
    vitals = idx.vitals_for(patient_fhir_id)
    vaso = idx.vasopressors_for(patient_fhir_id)

    return {
        "SpO2": vitals.get("SpO2"),
        "FiO2": vitals.get("FiO2"),
        "MAP": vitals.get("MAP"),
        "HR": vitals.get("HR"),
        "vasopressor": vaso["on_vasopressor"],
        "vasopressor_names": vaso["vasopressor_names"],
        "RR": vitals.get("RR"),
        "PEEP": vitals.get("PEEP"),
        "source": "MIMIC-IV FHIR Demo v2.1.0",
    }


def get_patient_by_mimic_id(
    mimic_id: str, fhir_dir: Optional[str] = None
) -> Optional[dict]:
    """Look up a patient record by their MIMIC subject_id string."""
    for p in _get_index(fhir_dir).patients():
        if p["mimic_id"] == mimic_id:
            return p
    return None


def list_fhir_resources(fhir_dir: Optional[str] = None) -> list[str]:
    """Return the FHIR resource type names available in the dataset."""
    d = _resolve(fhir_dir)
    names = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".ndjson.gz"):
            names.append(f.replace(".ndjson.gz", ""))
    return names
