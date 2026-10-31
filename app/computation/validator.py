"""
Mathematical and numerical input/output validator for ACI.
Ensures mathematical safety, bounds checking, and prevents arbitrary code execution.
"""

import re
import math
import ast
from typing import Any, Dict, List, Tuple, Union
import numpy as np

FORBIDDEN_IDENTIFIERS = {
    'eval', 'exec', 'open', 'compile', '__import__', 'getattr', 'setattr', 'delattr',
    'globals', 'locals', 'breakpoint', 'subprocess', 'shutil', 'os', 'sys', 'system',
    'popen', 'input', 'exit', 'quit'
}

APPROVED_MATH_FUNCTIONS = {
    'sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'asin', 'acos', 'atan',
    'sinh', 'cosh', 'tanh', 'sqrt', 'cbrt', 'exp', 'log', 'ln', 'abs',
    'round', 'floor', 'ceil', 'diff', 'integrate', 'derivative', 'integral',
    'limit', 'solve', 'sum', 'factorial', 'gamma', 'Matrix', 'pi', 'E', 'oo',
    'Derivative', 'Integral', 'Symbol', 'Function', 'Eq'
}

ALLOWED_AST_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
    ast.Call, ast.Tuple, ast.List, ast.Load, ast.UAdd, ast.USub,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv
)

ALLOWED_OPERATORS = (
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv
)

class SecurityError(Exception):
    """Raised when an expression attempts unsafe operations."""
    pass

class ComputationValidator:
    """
    Validates input variables, mathematical expressions, iteration budgets,
    and output results to guarantee mathematical precision and system safety.
    """

    MAX_ITERATIONS = 500_000
    MIN_ITERATIONS = 10
    DEFAULT_ITERATIONS = 10_000
    MAX_EXPRESSION_LENGTH = 1000
    MAX_AST_NODES = 120
    MAX_RECURSION_DEPTH = 15

    @classmethod
    def _validate_ast_tree(cls, tree: ast.AST) -> None:
        """
        Inspects parsed AST nodes against strict structural and callable allowlists.
        Does NOT execute code.
        """
        node_count = 0
        for node in ast.walk(tree):
            node_count += 1
            if node_count > cls.MAX_AST_NODES:
                raise SecurityError(f"Expression exceeds structural complexity limits ({cls.MAX_AST_NODES} nodes).")

            if not isinstance(node, ALLOWED_AST_NODES):
                # Restrict attribute access strictly to verified ODE syntax: e.g. y(x).diff(x)
                if isinstance(node, ast.Attribute):
                    if node.attr == 'diff' and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
                        if len(node.value.func.id) == 1 or node.value.func.id in {'Function', 'Derivative'}:
                            continue
                raise SecurityError(f"Security restriction: disallowed syntax node '{type(node).__name__}'.")

            if isinstance(node, ast.BinOp) and not isinstance(node.op, ALLOWED_OPERATORS):
                raise SecurityError(f"Security restriction: disallowed operator '{type(node.op).__name__}'.")

            if isinstance(node, ast.Name):
                if node.id in FORBIDDEN_IDENTIFIERS or (node.id.startswith('__') and node.id.endswith('__')):
                    raise SecurityError(f"Security restriction: prohibited identifier '{node.id}'.")

            if isinstance(node, ast.Call):
                if node.keywords:
                    raise SecurityError("Security restriction: keyword arguments are not allowed in mathematical expressions.")
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                    if func_name in FORBIDDEN_IDENTIFIERS:
                        raise SecurityError(f"Security restriction: prohibited function '{func_name}'.")
                    if func_name not in APPROVED_MATH_FUNCTIONS and len(func_name) > 1:
                        raise SecurityError(f"Security restriction: unwhitelisted callable '{func_name}'.")
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr != 'diff':
                        raise SecurityError(f"Security restriction: prohibited attribute call '{node.func.attr}'.")
                else:
                    raise SecurityError(f"Security restriction: disallowed call target '{type(node.func).__name__}'.")

    @classmethod
    def sanitize_math_expression(cls, expression: str) -> str:
        """
        Sanitizes and normalizes mathematical syntax for SymPy and numerical evaluators.
        Uses AST verification and rejects any dangerous keywords or arbitrary calls.
        """
        if not expression or not isinstance(expression, str):
            raise ValueError("Mathematical expression must be a non-empty string.")

        clean = expression.strip()
        if len(clean) > cls.MAX_EXPRESSION_LENGTH:
            raise ValueError(f"Expression exceeds maximum character limit ({cls.MAX_EXPRESSION_LENGTH}).")

        # Strip leading conversational intent markers (e.g. 'solve 2*x + 10 = 20')
        clean = re.sub(r'^(?:solve|equation)\s*(?:the\s*)?(?:equation\s*)?', '', clean, flags=re.IGNORECASE).strip()

        # Check regex for dangerous keywords with optional whitespace before '('
        dangerous_regex = r'\b(eval|exec|open|compile|__import__|getattr|setattr|delattr|globals|locals|breakpoint)\s*(\(|$)'
        if re.search(dangerous_regex, clean, re.IGNORECASE):
            raise SecurityError("Security restriction: expression contains prohibited token.")
        if re.search(r'\b(subprocess|shutil|os|sys)\b', clean, re.IGNORECASE):
            raise SecurityError("Security restriction: expression contains prohibited module token.")
        if re.search(r'__\w+__', clean):
            raise SecurityError("Security restriction: dunder attribute traversal is strictly prohibited.")

        # Normalize common natural language phrasing & operators
        clean = clean.replace("×", "*").replace("÷", "/").replace("^", "**")
        clean = clean.replace("−", "-").replace("·", "*")

        # Convert natural percentages (e.g. 25% of 800 -> (25/100)*800, 15% -> 0.15)
        clean = re.sub(r'(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)', r'(\1/100)*\2', clean, flags=re.IGNORECASE)
        clean = re.sub(r'(\d+(?:\.\d+)?)\s*%', r'(\1/100)', clean)

        # Single-equals algebraic equation handling: split and validate both sides independently
        if "=" in clean and not any(k in clean.lower() for k in ["==", "!=", "<=", ">="]):
            parts = clean.split("=", 1)
            lhs = cls.sanitize_math_expression(parts[0].strip())
            rhs = cls.sanitize_math_expression(parts[1].strip())
            return f"{lhs} = {rhs}"

        # Parse and inspect AST (never executed)
        try:
            tree = ast.parse(clean, mode='eval')
        except SyntaxError:
            # Fallback check for SymPy-specific notation
            for word in re.findall(r'[a-zA-Z_]\w*', clean):
                if word in FORBIDDEN_IDENTIFIERS or (word.startswith('__') and word.endswith('__')):
                    raise SecurityError(f"Security restriction: prohibited identifier '{word}'.")
            return clean

        cls._validate_ast_tree(tree)
        return clean

    @classmethod
    def validate_iteration_budget(cls, requested_iterations: Union[int, float, None]) -> int:
        """
        Bounds iteration requests to safe hardware limits to prevent CPU freezes or memory saturation.
        """
        if requested_iterations is None:
            return cls.DEFAULT_ITERATIONS
        try:
            val = int(requested_iterations)
        except (ValueError, TypeError):
            return cls.DEFAULT_ITERATIONS

        return max(cls.MIN_ITERATIONS, min(val, cls.MAX_ITERATIONS))

    @staticmethod
    def validate_numerical_array(data: Any, min_length: int = 1) -> np.ndarray:
        """
        Validates that an array contains clean, finite numbers without NaN or Inf.
        """
        if data is None:
            raise ValueError("Numerical array cannot be None.")

        try:
            arr = np.asarray(data, dtype=float)
        except (ValueError, TypeError) as e:
            raise ValueError(f"Failed to parse numerical array: {e}")

        if arr.size < min_length:
            raise ValueError(f"Array length {arr.size} is less than required minimum {min_length}.")

        if np.any(np.isnan(arr)):
            raise ValueError("Input array contains NaN (Not a Number) values.")

        if np.any(np.isinf(arr)):
            raise ValueError("Input array contains infinite values.")

        return arr

    @classmethod
    def _scan_node(cls, node: Any, path: str = "root", depth: int = 0, visited: set = None, warnings: list = None) -> List[str]:
        """
        Recursively scans arbitrary nested outputs for NaN, Infinity, circular references,
        and unsupported types.
        """
        if warnings is None:
            warnings = []
        if visited is None:
            visited = set()

        if node is None:
            warnings.append(f"Result at '{path}' is None.")
            return warnings

        if depth > cls.MAX_RECURSION_DEPTH:
            warnings.append(f"Node at '{path}' exceeds maximum nesting depth ({cls.MAX_RECURSION_DEPTH}); traversal halted.")
            return warnings

        # Circular reference check on container objects
        if isinstance(node, (list, tuple, set, dict, np.ndarray)):
            obj_id = id(node)
            if obj_id in visited:
                warnings.append(f"Circular reference detected at '{path}'.")
                return warnings
            visited.add(obj_id)

        try:
            # 1. Scalars
            if isinstance(node, (int, float, np.number)) and not isinstance(node, bool):
                if math.isnan(node) or np.isnan(node):
                    warnings.append(f"Field '{path}' contains NaN.")
                elif math.isinf(node) or np.isinf(node):
                    warnings.append(f"Field '{path}' contains Infinity.")
                elif abs(node) > 1e15:
                    warnings.append(f"Field '{path}' magnitude exceeds 1e15; possible precision truncation.")

            # 2. Complex numbers
            elif isinstance(node, (complex, np.complexfloating)):
                if math.isnan(node.real) or math.isnan(node.imag):
                    warnings.append(f"Field '{path}' contains complex NaN ({node}).")
                elif math.isinf(node.real) or math.isinf(node.imag):
                    warnings.append(f"Field '{path}' contains complex Infinity ({node}).")

            # 3. NumPy ndarray
            elif isinstance(node, np.ndarray):
                if np.issubdtype(node.dtype, np.floating) or np.issubdtype(node.dtype, np.complexfloating):
                    if np.any(np.isnan(node)):
                        warnings.append(f"NumPy array at '{path}' (shape {node.shape}) contains NaN.")
                    if np.any(np.isinf(node)):
                        warnings.append(f"NumPy array at '{path}' (shape {node.shape}) contains Infinity.")
                elif np.issubdtype(node.dtype, np.integer):
                    pass
                else:
                    for idx, item in np.ndenumerate(node):
                        cls._scan_node(item, path=f"{path}{list(idx)}", depth=depth+1, visited=visited, warnings=warnings)

            # 4. Dictionaries
            elif isinstance(node, dict):
                for k, v in node.items():
                    cls._scan_node(v, path=f"{path}.{k}", depth=depth+1, visited=visited, warnings=warnings)

            # 5. Lists, Tuples, Sets
            elif isinstance(node, (list, tuple, set)):
                for i, item in enumerate(node):
                    cls._scan_node(item, path=f"{path}[{i}]", depth=depth+1, visited=visited, warnings=warnings)

            # 6. Safe primitives
            elif isinstance(node, (str, bytes, bool)):
                pass

            # 7. Unsupported / Uninspectable types
            else:
                warnings.append(f"Node at '{path}' has unsupported/uninspectable type '{type(node).__name__}'.")

        except Exception as e:
            warnings.append(f"Error inspecting node at '{path}': {e}")

        return warnings

    @classmethod
    def validate_output(cls, result: Any) -> Tuple[bool, List[str]]:
        """
        Checks computational results for NaN, overflow infinities, or extreme values
        across all nested structures. Returns (is_valid, list_of_warnings).
        """
        warnings = cls._scan_node(result, path="root", depth=0, visited=set(), warnings=[])
        has_fatal = any('NaN' in w or 'Infinity' in w or 'None' in w or 'Circular' in w or 'unsupported' in w or 'depth' in w for w in warnings)
        return (not has_fatal and len(warnings) == 0), warnings
