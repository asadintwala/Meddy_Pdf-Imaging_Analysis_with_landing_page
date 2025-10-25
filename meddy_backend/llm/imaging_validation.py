# llm/imaging_validation.py
"""
Validation layer for imaging LLM outputs
Catches logical inconsistencies and medical implausibilities
"""

import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)


class ImagingOutputValidator:
    """Validates LLM outputs for internal consistency and medical plausibility"""
    
    def __init__(self):
        self.errors = []
        self.warnings = []
    
    def validate_imaging_response(self, llm_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate imaging LLM response for logical consistency
        Returns: validated output with errors/warnings logged
        """
        self.errors = []
        self.warnings = []
        
        # Extract key components (handle both old and new schema)
        overview = llm_output.get("overview", "").lower()
        abnormalities = llm_output.get("abnormalities", "").lower()
        abnormal_params = llm_output.get("abnormalParameters", [])
        
        # New schema fields
        primary_diagnosis = llm_output.get("primaryDiagnosis", "").lower()
        systematic_findings = llm_output.get("systematicFindings", {})
        
        # Rule 1: Check for contradictory diagnoses
        self._check_fracture_arthritis_contradiction(
            overview, abnormalities, primary_diagnosis, abnormal_params
        )
        
        # Rule 2: Check for hallucinated devices
        self._check_medical_device_claims(overview, abnormalities)
        
        # Rule 3: Validate parameter consistency
        self._check_parameter_consistency(abnormal_params)
        
        # Rule 4: Check for vague diagnoses
        self._check_diagnostic_specificity(llm_output)
        
        # Rule 5: Validate new schema fields
        self._check_systematic_completeness(systematic_findings)
        
        # Add validation metadata to output
        llm_output["_validation"] = {
            "errors": self.errors,
            "warnings": self.warnings,
            "validated": len(self.errors) == 0,
            "validation_version": "1.0"
        }
        
        if self.errors:
            logger.error(f"Validation ERRORS: {self.errors}")
        if self.warnings:
            logger.warning(f"Validation warnings: {self.warnings}")
        
        return llm_output
    
    def _check_fracture_arthritis_contradiction(
        self, 
        overview: str, 
        abnormalities: str,
        primary_diagnosis: str,
        params: List[Dict]
    ):
        """Detect if both acute fracture AND arthritis are claimed"""
        all_text = f"{overview} {abnormalities} {primary_diagnosis}"
        
        has_fracture = any(term in all_text 
                          for term in ["fracture", "fractured", "broken bone", "cortical break"])
        has_arthritis = any(term in all_text 
                           for term in ["arthritis", "osteoarthritis", "degenerative", 
                                       "osteophyte", "sclerosis", "joint space narrowing"])
        
        if has_fracture and has_arthritis:
            self.warnings.append(
                "Both acute fracture and arthritis mentioned - verify these are distinct findings"
            )
        
        # Check if "fracture" but parameters show only degenerative findings
        param_findings = []
        for p in params:
            # Handle both dict and string formats
            if isinstance(p, dict):
                param_text = f"{p.get('name', '')} {p.get('parameter', '')} {p.get('finding', '')}".lower()
            elif isinstance(p, str):
                param_text = p.lower()
            else:
                param_text = str(p).lower()
            param_findings.append(param_text)
        
        degenerative_keywords = ["osteophyte", "sclerosis", "narrowing", "arthritis", "degenerat"]
        
        if param_findings:
            all_degenerative = all(
                any(kw in finding for kw in degenerative_keywords) 
                for finding in param_findings if finding.strip()
            )
            
            if has_fracture and all_degenerative:
                self.errors.append(
                    "CRITICAL: Acute fracture claimed but all parameters show only degenerative changes"
                )
    
    def _check_medical_device_claims(self, overview: str, abnormalities: str):
        """Flag claims of casts/splints/hardware that may be hallucinated"""
        devices = ["cast", "splint", "plate", "screw", "rod", "pin", "wire", "fixation"]
        text = f"{overview} {abnormalities}"
        
        for device in devices:
            if device in text:
                self.warnings.append(
                    f"Medical device mentioned ({device}) - verify it's visible in images"
                )
    
    def _check_parameter_consistency(self, params: List[Dict]):
        """Ensure parameters make sense together"""
        if not params:
            return
        
        # Check for severity mismatches
        severities = []
        for p in params:
            if isinstance(p, dict):  # ✅ Only process dicts
                sev = str(p.get("severity", "")).lower()
                if sev:
                    severities.append(sev)
            elif isinstance(p, str):  # ✅ Handle string-style severity
                severities.append(p.lower())
        
        # If multiple severe findings, overview should reflect urgency
        if severities.count("severe") >= 2:
            self.warnings.append(
                "Multiple severe findings detected - ensure overview reflects urgency"
            )
    
    def _check_diagnostic_specificity(self, llm_output: Dict):
        """Ensure diagnoses are specific, not vague"""
        overview = llm_output.get("overview", "")
        primary_dx = llm_output.get("primaryDiagnosis", "")
        
        vague_phrases = [
            "may have", "possibly", "could be", "might be", "perhaps",
            "some kind of", "appears to show", "seems to"
        ]
        
        combined_text = f"{overview} {primary_dx}".lower()
        
        vague_count = sum(1 for phrase in vague_phrases if phrase in combined_text)
        if vague_count >= 2:
            self.warnings.append(
                "Multiple hedging phrases detected - consider more definitive language"
            )
    
    def _check_systematic_completeness(self, systematic_findings: Dict):
        """Ensure ABCS systematic review was completed"""
        if not systematic_findings:
            return
        
        expected_keys = ["alignment", "bones", "joints", "softTissues"]
        missing_keys = [key for key in expected_keys if key not in systematic_findings]
        
        if missing_keys:
            self.warnings.append(
                f"Incomplete systematic review - missing: {', '.join(missing_keys)}"
            )


def validate_and_log_imaging_output(llm_output: Dict) -> Dict:
    """
    Wrapper function to validate imaging outputs before returning to user
    Usage: validated = validate_and_log_imaging_output(llm_output)
    """
    validator = ImagingOutputValidator()
    validated_output = validator.validate_imaging_response(llm_output)
    
    # If critical errors, add disclaimer to patient-facing output
    if validated_output["_validation"]["errors"]:
        disclaimer = (
            "⚠️ IMPORTANT: This analysis may contain inconsistencies. "
            "Please ensure a qualified radiologist reviews these images. "
        )
        
        current_steps = validated_output.get("clearNextSteps", "")
        validated_output["clearNextSteps"] = disclaimer + current_steps
    
    return validated_output