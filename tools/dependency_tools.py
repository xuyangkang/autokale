"""Tools for dependency scanning and analysis."""

import ast
import subprocess
import sys
from pathlib import Path


def scan_dependencies(directory: str) -> list[str]:
    """Scan directory for Python dependencies using pipreqs.
    
    Args:
        directory: Directory to scan
        
    Returns:
        List of detected packages
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    
    try:
        # Run pipreqs
        result = subprocess.run(
            ["pipreqs", "--print", str(dir_path)],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        packages = []
        for line in result.stdout.split("\n"):
            line = line.strip()
            if line and "==" in line:
                pkg_name = line.split("==")[0].strip()
                if pkg_name:
                    packages.append(pkg_name)
        
        return packages
    except subprocess.TimeoutExpired:
        # Fallback: manual AST analysis
        return _scan_imports_fallback(dir_path)
    except FileNotFoundError:
        # pipreqs not installed, use fallback
        return _scan_imports_fallback(dir_path)


def _scan_imports_fallback(directory: Path) -> list[str]:
    """Fallback import scanning using AST."""
    imports = set()
    
    for py_file in directory.rglob("*.py"):
        try:
            with open(py_file, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read())
            
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imports.add(node.module.split(".")[0])
        except SyntaxError:
            continue
        except Exception:
            continue
    
    # Filter out standard library modules
    stdlib_modules = {
        "os", "sys", "json", "re", "math", "random", "datetime", "time",
        "collections", "itertools", "functools", "typing", "pathlib",
        "inspect", "hashlib", "base64", "urllib", "http", "io", "pickle",
        "copy", "warnings", "traceback", "string", "numbers", "decimal",
        "fractions", "statistics", "typing", "abc", "dataclasses"
    }
    
    return sorted([pkg for pkg in imports if pkg not in stdlib_modules])


def check_python_syntax(file_path: str) -> dict:
    """Check Python file for syntax errors.
    
    Args:
        file_path: Path to Python file
        
    Returns:
        Dictionary with validation result
    """
    path = Path(file_path)
    if not path.exists():
        return {
            "valid": False,
            "error": f"File not found: {file_path}"
        }
    
    try:
        with open(path, "r", encoding="utf-8") as f:
            source = f.read()
        
        ast.parse(source)
        return {
            "valid": True,
            "error": None
        }
    except SyntaxError as e:
        return {
            "valid": False,
            "error": f"Syntax error at line {e.lineno}: {e.msg}"
        }


def identify_framework(imports: list[str]) -> str:
    """Identify the primary ML framework from imports.
    
    Args:
        imports: List of imported packages
        
    Returns:
        Framework name (PyTorch, TensorFlow, Keras, JAX, ONNX, or General)
    """
    imports_lower = [i.lower() for i in imports]
    
    # Framework detection
    if any(i in imports_lower for i in ["torch", "pytorch", "lightning", "transformers"]):
        return "PyTorch"
    elif any(i in imports_lower for i in ["tensorflow", "tf"]):
        return "TensorFlow"
    elif any(i in imports_lower for i in ["keras"]):
        return "Keras"
    elif any(i in imports_lower for i in ["jax", "flax", "optax"]):
        return "JAX"
    elif any(i in imports_lower for i in ["onnx"]):
        return "ONNX"
    elif any(i in imports_lower for i in ["sklearn", "scikit-learn"]):
        return "Scikit-Learn"
    else:
        return "General"


def get_install_command(packages: list[str], framework: str = "General") -> str:
    """Generate pip install command for packages."""
    if not packages:
        return ""
    
    # Framework-specific optimizations
    cmd_parts = ["pip", "install"]
    
    if framework == "PyTorch":
        # Add CPU-only index for PyTorch
        cmd_parts.extend(["--index-url", "https://download.pytorch.org/whl/cpu"])
    
    cmd_parts.extend(packages)
    
    return " ".join(cmd_parts)


def analyze_cell_variables(source: str) -> dict[str, set[str]]:
    """Analyze a single cell's source code for defined and used variables.
    
    Args:
        source: Python source code
        
    Returns:
        Dictionary with 'defined' and 'used' sets of names
    """
    try:
        # Strip magics for AST parsing
        clean_lines = []
        for line in source.split("\n"):
            if line.strip().startswith(("%", "!")):
                clean_lines.append("# " + line)
            else:
                clean_lines.append(line)
        
        tree = ast.parse("\n".join(clean_lines))
        
        defined = set()
        used = set()
        
        for node in ast.walk(tree):
            # 1. Detect Names used (Loading)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                used.add(node.id)
            
            # 2. Detect Definitions at top level (roughly)
            # We filter for nodes that are direct children of Module to find "globals"
        
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if hasattr(node, "targets") else [node.target]
                for target in targets:
                    for name_node in ast.walk(target):
                        if isinstance(name_node, ast.Name):
                            defined.add(name_node.id)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    defined.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    defined.add(alias.asname or alias.name)

        # Remove built-ins and defined-in-cell from used
        import builtins
        builtin_names = set(dir(builtins))
        used = used - defined - builtin_names
        
        return {"defined": defined, "used": used}
    except Exception:
        return {"defined": set(), "used": set()}


def get_variable_flow(notebook_path: str) -> list[dict]:
    """Analyze a whole notebook to find cross-cell variable dependencies.
    
    Returns:
        List of cell analysis results with 'depends_on_cells'
    """
    import nbformat
    from pathlib import Path
    
    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
        
    flow = []
    global_registry = {} # name -> last_cell_index_that_defined_it
    
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
            
        analysis = analyze_cell_variables(cell.source)
        defined = analysis["defined"]
        used = analysis["used"]
        
        depends_on = set()
        for var in used:
            if var in global_registry:
                depends_on.add(global_registry[var])
        
        # Update registry with new definitions
        for var in defined:
            global_registry[var] = i
            
        flow.append({
            "cell_index": i,
            "defined": list(defined),
            "used": list(used),
            "depends_on_cells": sorted(list(depends_on))
        })
        
    return flow
