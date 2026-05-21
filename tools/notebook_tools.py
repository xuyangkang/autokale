"""Tools for working with Jupyter notebooks."""

import json
from pathlib import Path
from typing import Any
import nbformat


def read_notebook(notebook_path: str) -> dict[str, Any]:
    """Read a Jupyter notebook and return its content.
    
    Args:
        notebook_path: Path to the .ipynb file
        
    Returns:
        Dictionary with cells and metadata
    """
    path = Path(notebook_path)
    if not path.exists():
        raise FileNotFoundError(f"Notebook not found: {notebook_path}")
    
    with open(path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    
    # Extract code cells
    code_cells = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            code_cells.append({
                "index": i,
                "source": cell.source,
                "metadata": dict(cell.metadata),
                "tags": cell.metadata.get("tags", [])
            })
    
    return {
        "nbformat": nb.nbformat,
        "nbformat_minor": nb.nbformat_minor,
        "metadata": dict(nb.metadata),
        "code_cells": code_cells,
        "total_cells": len(nb.cells)
    }


def extract_code_cells(notebook_path: str, output_path: str) -> str:
    """Extract code cells from notebook to a Python file.
    
    Args:
        notebook_path: Path to input .ipynb
        output_path: Path to output .py
        
    Returns:
        Success message with output path
    """
    path = Path(notebook_path)
    if not path.exists():
        raise FileNotFoundError(f"Notebook not found: {notebook_path}")
    
    with open(path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    
    code_lines = []
    for cell in nb.cells:
        if cell.cell_type == "code":
            source = cell.source.strip()
            if source:
                # Comment out magic commands
                lines = source.split("\n")
                for line in lines:
                    stripped = line.strip()
                    if stripped.startswith(("!", "%")):
                        code_lines.append(f"# {line}")
                    else:
                        code_lines.append(line)
                code_lines.append("")  # Empty line between cells
                code_lines.append("")
    
    # Ensure output directory exists
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output, "w", encoding="utf-8") as f:
        f.write("\n".join(code_lines))
    
    return f"Extracted code to {output_path}"


def write_notebook(notebook_data: dict, output_path: str) -> str:
    """Write notebook data to a file.
    
    Args:
        notebook_data: Dictionary with notebook structure
        output_path: Path to write .ipynb
        
    Returns:
        Success message
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    
    # Create nbformat Notebook
    nb = nbformat.v4.new_notebook()
    nb.metadata = notebook_data.get("metadata", {})
    nb.cells = notebook_data.get("cells", [])
    
    with open(output, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    
    return f"Wrote notebook to {output_path}"


def parse_notebook_structure(notebook_path: str) -> dict[str, Any]:
    """Parse notebook to understand its structure for annotation.
    
    Args:
        notebook_path: Path to .ipynb
        
    Returns:
        Dictionary with structure analysis
    """
    path = Path(notebook_path)
    if not path.exists():
        raise FileNotFoundError(f"Notebook not found: {notebook_path}")
    
    with open(path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    
    analysis = {
        "imports": [],
        "functions": [],
        "classes": [],
        "pipeline_parameters": [],
        "code_blocks": [],
        "markdown_cells": 0,
        "code_cells": 0
    }
    
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "markdown":
            analysis["markdown_cells"] += 1
        elif cell.cell_type == "code":
            analysis["code_cells"] += 1
            source = cell.source.strip()
            if not source:
                continue
            
            # Check for imports
            if source.startswith(("import ", "from ")):
                for line in source.split("\n"):
                    line = line.strip()
                    if line.startswith(("import ", "from ")):
                        analysis["imports"].append(line)
            
            # Check for function definitions
            if "def " in source:
                for line in source.split("\n"):
                    if line.strip().startswith("def "):
                        func_name = line.split("def ")[1].split("(")[0].strip()
                        analysis["functions"].append({
                            "name": func_name,
                            "cell_index": i
                        })
            
            # Check for class definitions
            if "class " in source:
                for line in source.split("\n"):
                    if line.strip().startswith("class "):
                        class_name = line.split("class ")[1].split("(")[0].split(":")[0].strip()
                        analysis["classes"].append({
                            "name": class_name,
                            "cell_index": i
                        })
            
            # Check for pipeline parameters (UPPERCASE assignments)
            for line in source.split("\n"):
                line = line.strip()
                if line and not line.startswith("#"):
                    # Look for constants like EPOCHS = 10
                    if "=" in line:
                        parts = line.split("=")
                        if len(parts) >= 2:
                            var_name = parts[0].strip()
                            if var_name.isupper() and var_name.isidentifier():
                                analysis["pipeline_parameters"].append({
                                    "name": var_name,
                                    "cell_index": i,
                                    "line": line
                                })
            
            # Add to code blocks
            analysis["code_blocks"].append({
                "index": i,
                "source_preview": source[:200] + "..." if len(source) > 200 else source
            })
    
    return analysis
