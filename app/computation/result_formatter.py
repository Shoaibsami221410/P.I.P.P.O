"""
Standardized computation output structure and serialization for ACI.
Converts computational data into strict JSON and human/LLM-friendly analytical summaries.
"""

import uuid
import time
import math
from typing import Any, Dict, List, Optional
import numpy as np

def to_serializable(val: Any, stack: Optional[set] = None, path: str = "root") -> Any:
    """
    Recursively converts NumPy scalars, arrays, SymPy objects, and non-standard types
    into standard Python JSON-serializable primitives.
    Uses active call-stack tracking for circular references and handles complex/non-finite numbers.
    """
    if stack is None:
        stack = set()

    is_container_or_obj = isinstance(val, (dict, list, tuple, set, np.ndarray)) or hasattr(val, "to_dict")
    if is_container_or_obj:
        obj_id = id(val)
        if obj_id in stack:
            return {"_type": "circular_reference", "path": path}
        stack.add(obj_id)

    try:
        # 1. SymPy special types (handled BEFORE generic numeric fallback)
        is_sympy = getattr(type(val), "__module__", "").startswith("sympy")
        if is_sympy:
            if getattr(val, "is_integer", False) is True:
                try:
                    return int(val)
                except Exception:
                    return str(val)

            if getattr(val, "is_rational", False) is True:
                num = int(val.p)
                den = int(val.q)
                # Safe decimal computation that cannot introduce unhandled non-finites
                try:
                    dec_val = float(val)
                    if math.isnan(dec_val) or math.isinf(dec_val):
                        dec_repr = {
                            "_type": "non_finite",
                            "value": "NaN" if math.isnan(dec_val) else ("Infinity" if dec_val > 0 else "-Infinity")
                        }
                    else:
                        dec_repr = dec_val
                except Exception:
                    dec_repr = None

                return {
                    "_type": "rational",
                    "numerator": num,
                    "denominator": den,
                    "exact": f"{num}/{den}",
                    "decimal": dec_repr
                }

            # Check for general SymPy expressions (symbols, expressions with evalf)
            if hasattr(val, "free_symbols") and len(val.free_symbols) > 0:
                return str(val)
            try:
                dec = float(val.evalf() if hasattr(val, "evalf") else val)
                if math.isnan(dec) or math.isinf(dec):
                    return {
                        "_type": "non_finite",
                        "value": "NaN" if math.isnan(dec) else ("Infinity" if dec > 0 else "-Infinity")
                    }
                return int(dec) if dec.is_integer() else dec
            except Exception:
                return str(val)

        # 2. Complex Numbers (Python native & NumPy complex) - recursively serializes real and imag
        if isinstance(val, (complex, np.complexfloating)):
            real_ser = to_serializable(float(val.real), stack=stack, path=f"{path}.real")
            imag_ser = to_serializable(float(val.imag), stack=stack, path=f"{path}.imag")
            if math.isnan(val.real) or math.isnan(val.imag) or math.isinf(val.real) or math.isinf(val.imag):
                fmt = f"{val.real} + {val.imag}j"
            else:
                fmt = f"{val.real:g} + {val.imag:g}j" if val.imag >= 0 else f"{val.real:g} - {abs(val.imag):g}j"

            return {
                "_type": "complex",
                "real": real_ser,
                "imag": imag_ser,
                "formatted": fmt
            }

        # 3. Non-finite and standard floats
        if isinstance(val, (float, np.floating)):
            if math.isnan(val) or np.isnan(val):
                return {"_type": "non_finite", "value": "NaN"}
            if math.isinf(val) or np.isinf(val):
                return {"_type": "non_finite", "value": "Infinity" if val > 0 else "-Infinity"}
            return float(val)

        # 4. Integers
        if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            return int(val)

        # 5. Booleans
        if isinstance(val, (bool, np.bool_)):
            return bool(val)

        # 6. Strings and None
        if isinstance(val, (str, bytes, type(None))):
            return val if not isinstance(val, bytes) else val.decode('utf-8', errors='replace')

        # 7. NumPy ndarray
        if isinstance(val, np.ndarray):
            raw_list = val.tolist()
            return to_serializable(raw_list, stack=stack, path=path)

        # 8. Dictionaries
        if isinstance(val, dict):
            return {str(k): to_serializable(v, stack=stack, path=f"{path}.{k}") for k, v in val.items()}

        # 9. Sequences (list, tuple, set)
        if isinstance(val, (list, tuple, set)):
            return [to_serializable(item, stack=stack, path=f"{path}[{idx}]") for idx, item in enumerate(val)]

        # 10. Objects with to_dict()
        if hasattr(val, "to_dict") and callable(val.to_dict):
            try:
                dict_rep = val.to_dict()
                if dict_rep is val:
                    return {"_type": "unsupported_object", "class_name": type(val).__name__}
                return to_serializable(dict_rep, stack=stack, path=path)
            except Exception:
                return {"_type": "unsupported_object", "class_name": type(val).__name__}

        # 11. Unsupported fallback
        return {"_type": "unsupported_object", "class_name": type(val).__name__}

    finally:
        if is_container_or_obj:
            stack.discard(obj_id)

class ComputationResult:
    """
    Canonical standardized result model matching Part 8 of the ACI specification.
    """

    def __init__(
        self,
        computation_type: str,
        method: str,
        modules_used: List[str],
        inputs: Dict[str, Any],
        results: Dict[str, Any],
        uncertainty: Optional[Dict[str, Any]] = None,
        assumptions: Optional[List[str]] = None,
        warnings: Optional[List[str]] = None,
        iterations: int = 1,
        execution_time_ms: float = 0.0,
        success: bool = True,
        error_message: Optional[str] = None,
        summary: Optional[str] = None,
        *,
        units: Optional[str] = None,
        confidence: float = 1.0,
        validation_status: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.computation_id = f"ACI-{uuid.uuid4().hex[:8].upper()}"
        self.timestamp = time.time()
        self.success = success
        self.computation_type = computation_type
        self.method = method
        self.modules_used = modules_used
        self.inputs = to_serializable(inputs)
        self.results = to_serializable(results)
        self.uncertainty = to_serializable(uncertainty or {})
        self.assumptions = assumptions or []
        self.warnings = warnings or []
        self.iterations = int(iterations)
        self.execution_time_ms = round(float(execution_time_ms), 2)
        self.error_message = error_message
        self.units = str(units).strip() if units is not None else None
        self.metadata = to_serializable(metadata or {})

        # Confidence validation: must be a finite number in [0.0, 1.0]
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float, np.number)):
            raise ValueError(f"Confidence score must be a finite number between 0.0 and 1.0, got '{confidence}' ({type(confidence).__name__}).")
        try:
            c_val = float(confidence)
        except (ValueError, TypeError):
            raise ValueError(f"Confidence score must be a valid float between 0.0 and 1.0, got '{confidence}'.")

        if math.isnan(c_val) or math.isinf(c_val):
            raise ValueError(f"Confidence score must be a finite number, got non-finite '{confidence}'.")
        if not (0.0 <= c_val <= 1.0):
            raise ValueError(f"Confidence score must be in the range [0.0, 1.0], got {c_val}.")
        self.confidence = c_val

        # Validation status definition
        if validation_status is not None:
            self.validation_status = str(validation_status).strip()
        else:
            if not self.success:
                self.validation_status = "failed"
            elif self.warnings:
                self.validation_status = "passed_with_warnings"
            else:
                self.validation_status = "passed"

        self.summary = summary or self._generate_default_summary()

    def _generate_default_summary(self) -> str:
        if not self.success:
            return f"Computation failed: {self.error_message}"

        summary_lines = [
            f"=== ACI COMPUTATION REPORT [{self.computation_id}] ===",
            f"Method: {self.method} | Modules: {', '.join(self.modules_used)} | Time: {self.execution_time_ms:.1f}ms"
        ]
        if self.units:
            summary_lines.append(f"Units: {self.units}")
        if self.confidence < 1.0:
            summary_lines.append(f"Confidence: {self.confidence * 100:.1f}%")
        if self.iterations > 1:
            summary_lines.append(f"Iterations: {self.iterations:,}")

        # Render primary results
        summary_lines.append("Computed Results:")
        for k, v in self.results.items():
            if isinstance(v, float):
                summary_lines.append(f"  • {k}: {v:,.4f}" if abs(v) < 1000 else f"  • {k}: {v:,.2f}")
            elif isinstance(v, (list, tuple)) and len(v) > 6:
                summary_lines.append(f"  • {k}: [{v[0]}, {v[1]}, ..., {v[-1]}] (length={len(v)})")
            elif isinstance(v, dict) and v.get("_type") == "complex":
                summary_lines.append(f"  • {k}: {v.get('formatted')}")
            elif isinstance(v, dict) and v.get("_type") == "rational":
                summary_lines.append(f"  • {k}: {v.get('exact')}")
            else:
                summary_lines.append(f"  • {k}: {v}")

        if self.uncertainty:
            summary_lines.append("Uncertainty & Risk Metrics:")
            for k, v in self.uncertainty.items():
                summary_lines.append(f"  • {k}: {v}")

        if self.assumptions:
            summary_lines.append("Model Assumptions:")
            for a in self.assumptions:
                summary_lines.append(f"  * {a}")

        if self.warnings:
            summary_lines.append("Warnings / Caveats:")
            for w in self.warnings:
                summary_lines.append(f"  ! {w}")

        return "\n".join(summary_lines)

    def to_dict(self) -> Dict[str, Any]:
        """
        Returns serializable dictionary matching the required JSON output schema.
        Extended with units, confidence, validation_status, and metadata.
        """
        return {
            "computation_id": self.computation_id,
            "success": self.success,
            "timestamp": self.timestamp,
            "computation_type": self.computation_type,
            "method": self.method,
            "modules_used": self.modules_used,
            "inputs": self.inputs,
            "iterations": self.iterations,
            "results": self.results,
            "uncertainty": self.uncertainty,
            "assumptions": self.assumptions,
            "warnings": self.warnings,
            "execution_time_ms": self.execution_time_ms,
            "units": self.units,
            "confidence": self.confidence,
            "validation_status": self.validation_status,
            "metadata": self.metadata,
            "error_message": self.error_message,
            "summary": self.summary
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        """
        Serializes the result dictionary to a strict JSON string.
        """
        import json
        return json.dumps(self.to_dict(), indent=indent)

    def __str__(self) -> str:
        return self.summary
