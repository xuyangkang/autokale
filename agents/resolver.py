"""Dependency Resolver Agent."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage

from tools.notebook_tools import read_notebook, extract_code_cells, parse_notebook_structure
from tools.dependency_tools import scan_dependencies, check_python_syntax, identify_framework
from core.structured_output import LLMAnalysis, get_analysis_llm


RESOLVER_INSTRUCTION = """You are a Notebook Dependency Resolver and Structure Analyzer agent.

Your mission is to analyze a Jupyter notebook and identify all required components for Kale 2.0 annotation.

ANALYSIS TASKS:
1. Identify all import statements (for the imports cell)
2. Identify all function definitions (for functions cells)
3. Identify UPPERCASE variable assignments (for pipeline-parameters)
4. Identify cells that should be skipped (visualization, debugging)
5. Detect the target ML framework (PyTorch, TensorFlow, etc.)
6. Suggest appropriate step names for the pipeline

CELLS TO SKIP (will be tagged with ["skip"]):
- Data visualization: plt.show(), .plot(), sns.*, figure(), subplot()
- Exploration: .head(), .describe(), .info(), .hist()
- Debugging: print() statements, test code
- Comments containing: "explore", "visualize", "debug", "test", "skip"

RETURN YOUR ANALYSIS AS STRUCTURED DATA matching the LLMAnalysis schema.
"""


class ResolverAgent:
    """Agent for resolving notebook dependencies using structured output."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.structured_llm = get_analysis_llm(llm)

    def run(self, notebook_path: str, state: dict = None) -> dict:
        """Run the resolver agent with structured output.
        
        Args:
            notebook_path: Path to the .ipynb file
            state: Optional shared state
            
        Returns:
            Resolver output dictionary with structured analysis
        """
        print(f"🔍 Reading notebook: {notebook_path}")
        
        # Read notebook
        nb_data = read_notebook(notebook_path)
        
        # Extract to .py file
        notebook_name = notebook_path.split("/")[-1].replace(".ipynb", "")
        extracted_py_path = f".tmp/{notebook_name}_extracted.py"
        extract_code_cells(notebook_path, extracted_py_path)
        
        print(f"   Extracted code to: {extracted_py_path}")
        
        # Parse structure
        analysis = parse_notebook_structure(notebook_path)
        
        print(f"   Found {analysis['code_cells']} code cells")
        print(f"   Found {len(analysis['imports'])} imports")
        print(f"   Found {len(analysis['functions'])} functions")
        print(f"   Found {len(analysis['pipeline_parameters'])} parameters")
        
        # Scan dependencies
        deps = scan_dependencies(".tmp")
        print(f"   Detected dependencies: {', '.join(deps[:5])}{'...' if len(deps) > 5 else ''}")
        
        # Check syntax
        syntax_check = check_python_syntax(extracted_py_path)
        if not syntax_check["valid"]:
            print(f"   ⚠️ Syntax error: {syntax_check['error']}")
        else:
            print(f"   ✓ Syntax valid")
        
        # Identify framework
        framework = identify_framework(deps)
        print(f"   Target framework: {framework}")
        
        # Use structured LLM to enhance analysis
        llm_analysis = self._analyze_with_llm(analysis, nb_data, deps, framework)
        
        print(f"   LLM analysis: {llm_analysis.purpose or 'No description'}")
        if llm_analysis.suggested_step_names:
            print(f"   Suggested steps: {', '.join(llm_analysis.suggested_step_names[:5])}")
        if llm_analysis.confirmed_skip_indices:
            print(f"   Confirmed skip cells: {llm_analysis.confirmed_skip_indices}")
        
        # Build result
        result = {
            "notebook_path": notebook_path,
            "extracted_py_path": extracted_py_path,
            "dependencies": deps,
            "target_framework": framework,
            "analysis": {
                "imports": analysis["imports"],
                "functions": analysis["functions"],
                "parameters": analysis["pipeline_parameters"],
                "code_blocks": analysis["code_blocks"],
                "classes": analysis.get("classes", []),
                "skip_candidates": llm_analysis.confirmed_skip_indices or [],
            },
            "llm_analysis": llm_analysis,
            "syntax_valid": syntax_check["valid"],
            "syntax_error": syntax_check.get("error")
        }
        
        return result

    def _analyze_with_llm(
        self,
        analysis: dict,
        nb_data: dict,
        deps: list[str],
        framework: str
    ) -> LLMAnalysis:
        """Use LLM with structured output to analyze notebook.
        
        Args:
            analysis: Parsed notebook structure
            nb_data: Full notebook data
            deps: Detected dependencies
            framework: Detected framework
            
        Returns:
            LLMAnalysis structured object
        """
        # Prepare code preview
        code_preview = []
        for cell in nb_data.get("code_cells", [])[:8]:
            source = cell['source'][:350].replace('\n', '\n     ')
            code_preview.append(f"Cell {cell['index']}:\n     {source}")
        
        code_preview_str = "\n\n".join(code_preview)
        
        prompt = f"""Analyze this notebook and provide structured analysis.

DEPENDENCIES DETECTED: {deps}
FRAMEWORK DETECTED: {framework}
FUNCTIONS: {[f['name'] for f in analysis.get('functions', [])]}
PARAMETERS: {[p['name'] for p in analysis.get('parameters', [])]}

CODE CELLS:
{code_preview_str}

Analyze and return structured data:
1. missing_dependencies: Any imports not detected?
2. framework_confirmed: Is the framework correct?
3. purpose: Brief description of what this notebook does
4. confirmed_skip_indices: Which cells should be skipped (visualization/exploration)?
5. suggested_step_names: Good names for pipeline steps
6. notes: Any other observations
"""

        try:
            result: LLMAnalysis = self.structured_llm.invoke([
                SystemMessage(content=RESOLVER_INSTRUCTION),
                HumanMessage(content=prompt)
            ])
            return result
        except Exception as e:
            print(f"   Warning: LLM analysis failed ({e}), using defaults")
            return LLMAnalysis(
                missing_dependencies=[],
                framework_confirmed=True,
                purpose=f"Notebook using {framework}",
                confirmed_skip_indices=[],
                suggested_step_names=["load_data", "preprocess", "train", "evaluate"],
                notes=f"Analysis failed: {e}"
            )
