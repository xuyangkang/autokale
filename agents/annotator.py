"""Notebook Annotator Agent for Kale 2.0 - Uses Structured Output Only."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage

from tools.notebook_tools import read_notebook
from tools.knowledge_tools import read_failure_log, read_rules
from core.structured_output import StepPlan, get_step_plan_llm


ANNOTATOR_INSTRUCTION = """You are a Kale 2.0 Notebook Annotator agent.

Your mission is to create a complete annotation plan for a Jupyter notebook so Kale can convert it to a Kubeflow Pipeline.

KALE 2.0 ANNOTATION RULES:

1. imports: Single cell with ALL import statements (first cell)
2. pipeline-parameters: Cell with UPPERCASE assignments (EPOCHS = 10)
3. functions: Helper function definitions (multiple cells allowed)
4. skip: Exclude cell from pipeline (visualization, exploration)
5. step:NAME: Define pipeline step (use lowercase with underscores)
6. prev:STEPNAME: Declare dependency on previous step

STEP ORGANIZATION:
- Linear: load_data → preprocess → train → evaluate
- Parallel: preprocessing → [model_a, model_b, model_c] → results

DEPENDENCY RULES:
- Add prev: only when data flows between steps
- Multiple prev: tags allowed for multiple dependencies
- Kale auto-marshals variables based on prev: declarations

RETURN YOUR PLAN AS STRUCTURED DATA matching the StepPlan schema.
"""


class AnnotatorAgent:
    """Agent for annotating notebooks using structured output only."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.structured_llm = get_step_plan_llm(llm)

    def run(
        self,
        notebook_path: str,
        resolver_output: dict,
        state: dict = None
    ) -> dict:
        """Run the annotator with structured output."""
        from tools.dependency_tools import get_variable_flow
        
        print(f"\n📝 Creating Kale 2.0 annotation plan")
        
        # Read knowledge base
        failure_log = read_failure_log()
        rules = read_rules()
        
        # Get variable flow
        print(f"   Analyzing variable dependencies (AST)...")
        variable_flow = get_variable_flow(notebook_path)
        
        # Get analysis
        analysis = resolver_output.get("analysis", {})
        imports = analysis.get("imports", [])
        functions = analysis.get("functions", [])
        parameters = analysis.get("parameters", [])
        skip_candidates = analysis.get("skip_candidates", [])
        
        # Read notebook
        nb_data = read_notebook(notebook_path)
        
        # Create structured annotation plan
        plan = self._create_plan(
            nb_data=nb_data,
            imports=imports,
            functions=functions,
            parameters=parameters,
            skip_candidates=skip_candidates,
            failure_log=failure_log,
            rules=rules,
            variable_flow=variable_flow
        )
        
        # Print plan summary
        print(f"   Pipeline: {plan.kale_metadata.pipeline_name}")
        print(f"   Steps ({len(plan.steps)}):")
        for step in plan.steps:
            deps = f" ← {', '.join(step.prev)}" if step.prev else ""
            print(f"     • {step.name}: cells {step.cell_indices}{deps}")
        print(f"   Imports: {len(plan.imports or imports)}")
        print(f"   Parameters: {len(plan.parameters)}")
        print(f"   Functions: {len(plan.functions or functions)}")
        if plan.skip_indices:
            print(f"   Skip cells: {plan.skip_indices}")
        
        # Create annotated notebook
        notebook_name = notebook_path.split("/")[-1].replace(".ipynb", "")
        annotated_path = f".tmp/{notebook_name}_annotated.ipynb"
        
        self._write_annotated_notebook(
            notebook_path=notebook_path,
            output_path=annotated_path,
            plan=plan,
            fallback_imports=imports,
            fallback_functions=functions
        )
        
        print(f"   ✓ Annotated notebook: {annotated_path}")
        
        return {
            "annotated_notebook_path": annotated_path,
            "original_notebook": notebook_path,
            "plan": plan,
            "steps_count": len(plan.steps),
            "skip_count": len(plan.skip_indices),
            "reasoning": plan.reasoning
        }

    def _create_plan(
        self,
        nb_data: dict,
        imports: list[str],
        functions: list[dict],
        parameters: list[dict],
        skip_candidates: list[int],
        failure_log: str,
        rules: str,
        variable_flow: list[dict]
    ) -> StepPlan:
        """Create annotation plan using structured LLM output.
        
        Args:
            nb_data: Notebook data
            imports: Detected imports
            functions: Detected functions
            parameters: Detected parameters
            skip_candidates: Suggested cells to skip
            failure_log: Previous failures
            rules: Knowledge rules
            
        Returns:
            StepPlan structured object
        """
        # Build code preview
        code_cells = nb_data.get("code_cells", [])
        code_preview = []
        for cell in code_cells[:20]: # Show more cells for context
            source = cell['source'][:400].replace('\n', '\n     ')
            code_preview.append(f"Cell {cell['index']}:\n     {source}")
        code_preview_str = "\n\n".join(code_preview)
        
        # Build variable flow summary
        variable_flow_str = ""
        for flow in variable_flow:
            if flow["used"] and flow["depends_on_cells"]:
                variable_flow_str += f"- Cell {flow['cell_index']} uses {flow['used']} from cells {flow['depends_on_cells']}\n"
        
        prompt = f"""Create a complete Kale 2.0 annotation plan.

DETECTED IMPORTS:
{imports[:15]}

DETECTED FUNCTIONS:
{[f['name'] for f in functions[:10]]}

DETECTED PARAMETERS:
{[p['name'] for p in parameters[:8]]}

SKIP CANDIDATES:
{skip_candidates}

{f"PREVIOUS FAILURES:\n{failure_log[:600]}\n" if failure_log else ""}

{f"RULES:\n{rules[:1000]}\n" if rules else ""}

CODE CELLS:
{code_preview_str}

DETECTED DATA FLOW (AST Analysis):
{variable_flow_str}

Create a StepPlan with:
1. Complete list of imports
2. Pipeline parameters with values
3. Function names to include
4. Well-defined steps with dependencies (MUST include 'prev' for any data flow dependencies found above)
5. Cells to skip
6. Kale metadata (pipeline name, description)
7. Reasoning for your decisions
"""

        try:
            plan: StepPlan = self.structured_llm.invoke([
                SystemMessage(content=ANNOTATOR_INSTRUCTION),
                HumanMessage(content=prompt)
            ])
            
            # Enforce unique cell assignments and auto-fix dependencies
            plan = self._post_process_plan(plan, variable_flow)
            
            return plan
            
        except Exception as e:
            print(f"   Error in structured output: {e}")
            print(f"   Using basic defaults - pipeline may need manual tuning")
            
            # Return minimal valid plan
            return StepPlan(
                imports=imports,
                parameters=[StepPlan.Parameter(name=p.get("name", "PARAM"), value="None") for p in parameters[:5]],
                functions=[f.get("name", "func") for f in functions[:5]],
                steps=[
                    StepPlan.Step(name=f"step_{i}", cell_indices=[i+3], prev=[])
                    for i in range(min(4, len(code_cells)))
                ],
                skip_indices=skip_candidates,
                kale_metadata=StepPlan.KaleMetadata(
                    pipeline_name="kale-pipeline",
                    pipeline_description="Auto-generated pipeline",
                    experiment_name="Kale-Pipeline-Experiment"
                ),
                reasoning=f"Fallback due to LLM error: {e}"
            )

    def _write_annotated_notebook(
        self,
        notebook_path: str,
        output_path: str,
        plan: StepPlan,
        fallback_imports: list[str],
        fallback_functions: list[dict]
    ) -> None:
        """Write annotated notebook based on plan.
        
        Preserves original notebook structure (markdown, etc.) and injects Kale tags.
        """
        import nbformat
        import copy
        
        with open(notebook_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        
        new_nb = nbformat.v4.new_notebook()
        new_nb.metadata = nb.metadata
        
        # Set Kale metadata
        if "kubeflow_notebook" not in new_nb.metadata:
            new_nb.metadata["kubeflow_notebook"] = {}
        
        kale_meta = new_nb.metadata["kubeflow_notebook"]
        kale_meta.update({
            "pipeline_name": plan.kale_metadata.pipeline_name,
            "experiment_name": plan.kale_metadata.experiment_name,
            "pipeline_description": plan.kale_metadata.pipeline_description,
            "volumes": []
        })
        
        new_cells = []
        
        # 1. SPECIAL KALE CELLS (Placed at the top for clarity)
        
        # 1.a. Consolidated Imports cell
        imports_to_use = plan.imports if plan.imports else fallback_imports
        if imports_to_use:
            imports_source = "\n".join(imports_to_use)
            imports_source = self._strip_magics(imports_source)
            imports_cell = nbformat.v4.new_code_cell(imports_source)
            imports_cell.metadata["tags"] = ["imports"]
            imports_cell.metadata["kale_note"] = "Consolidated imports for Kale"
            new_cells.append(imports_cell)
        
        # 1.b. Pipeline Parameters cell
        if plan.parameters:
            params_lines = []
            for p in plan.parameters:
                line = p.line if p.line else f"{p.name} = {p.value}"
                params_lines.append(line)
            params_cell = nbformat.v4.new_code_cell("\n".join(params_lines))
            params_cell.metadata["tags"] = ["pipeline-parameters"]
            params_cell.metadata["kale_note"] = "Pipeline parameters"
            new_cells.append(params_cell)
        
        # 1.c. Functions cell
        if plan.functions:
            func_sources = []
            for func_name in plan.functions:
                for func_meta in fallback_functions:
                    if func_meta.get("name") == func_name:
                        source = self._extract_function_source(nb, func_meta)
                        if source:
                            func_sources.append(source)
            
            if func_sources:
                funcs_source = "\n\n".join(func_sources)
                funcs_source = self._strip_magics(funcs_source)
                funcs_cell = nbformat.v4.new_code_cell(funcs_source)
                funcs_cell.metadata["tags"] = ["functions"]
                funcs_cell.metadata["kale_note"] = "Helper functions"
                new_cells.append(funcs_cell)
        
        # 2. ORIGINAL CELLS (Preserved and tagged)
        
        # Build step mapping for easy lookup
        cell_step_map = {}
        for step in plan.steps:
            for idx in step.cell_indices:
                cell_step_map[idx] = {
                    "name": step.name,
                    "prev": step.prev
                }
        
        for i, original_cell in enumerate(nb.cells):
            # Create a clone of the original cell to preserve all metadata/outputs/execution_count
            cell = copy.deepcopy(original_cell)
            
            # Ensure "tags" is a list in metadata
            if "tags" not in cell.metadata or not isinstance(cell.metadata["tags"], list):
                cell.metadata["tags"] = []
                
            # If it's a code cell, add Kale tags and strip magics
            if cell.cell_type == "code":
                source = cell.source.strip()
                
                # Check if it should be skipped
                if i in plan.skip_indices:
                    if "skip" not in cell.metadata["tags"]:
                        cell.metadata["tags"].append("skip")
                
                # Check if it belongs to a step
                elif i in cell_step_map:
                    step_info = cell_step_map[i]
                    
                    # Add step tag
                    step_tag = f"step:{step_info['name']}"
                    if step_tag not in cell.metadata["tags"]:
                        cell.metadata["tags"].append(step_tag)
                    
                    # Add prev tags
                    for prev in step_info.get("prev", []):
                        prev_tag = f"prev:{prev}"
                        if prev_tag not in cell.metadata["tags"]:
                            cell.metadata["tags"].append(prev_tag)
                    
                    # Strip magics for Kale steps
                    cell.source = self._strip_magics(cell.source)
                
                # If it's an empty cell or just comments, skip it for safety
                if not source or all(line.strip().startswith("#") for line in source.split("\n") if line.strip()):
                    if "skip" not in cell.metadata["tags"]:
                        cell.metadata["tags"].append("skip")

            new_cells.append(cell)
        
        new_nb.cells = new_cells
        
        # Write
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            nbformat.write(new_nb, f)


    def _extract_function_source(self, nb: "nbformat.NotebookNode", func_meta: dict) -> str:
        """Extract function source from notebook.
        
        Args:
            nb: Notebook node
            func_meta: Function metadata from Resolver
            
        Returns:
            Extracted source code
        """
        cell_idx = func_meta.get("cell_index", -1)
        func_name = func_meta.get("name", "")
        
        if 0 <= cell_idx < len(nb.cells):
            cell = nb.cells[cell_idx]
            if cell.cell_type == "code":
                source = cell.source.strip()
                
                # If the cell contains more than just this function, we might want to 
                # extract just the function, but for Kale it's often safer to include 
                # the whole cell if it's meant to be a helper cell.
                # Here we return the whole cell source to ensure all context is preserved.
                return source
        
        # Fallback: if we can't find by index, search all cells for 'def func_name'
        for cell in nb.cells:
            if cell.cell_type == "code" and f"def {func_name}" in cell.source:
                return cell.source.strip()
                
        return f"# Error: Could not extract source for function {func_name}"

    def _strip_magics(self, source: str) -> str:
        """Strip IPython magics and shell commands from source."""
        lines = source.split("\n")
        clean_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("%") or stripped.startswith("!"):
                clean_lines.append(f"# {line} # Stripped by nb2kf-cpu-kale")
            else:
                clean_lines.append(line)
        return "\n".join(clean_lines)

    def _post_process_plan(self, plan: StepPlan, variable_flow: list[dict]) -> StepPlan:
        """Post-process plan to ensure unique cell assignments and correct dependencies."""
        
        # 1. Enforce unique cell assignments (LIFO: last step wins or merge?)
        # Let's go with "first step wins" to preserve LLM's logical grouping
        seen_cells = set()
        for step in plan.steps:
            unique_indices = []
            for idx in step.cell_indices:
                if idx not in seen_cells:
                    unique_indices.append(idx)
                    seen_cells.add(idx)
            step.cell_indices = unique_indices
        
        # 2. Map cell index to step name
        cell_to_step = {}
        for step in plan.steps:
            for idx in step.cell_indices:
                cell_to_step[idx] = step.name
        
        # 3. Auto-fix dependencies (prev) based on AST flow
        for flow in variable_flow:
            consumer_cell = flow["cell_index"]
            consumer_step = cell_to_step.get(consumer_cell)
            
            if not consumer_step:
                continue
                
            for producer_cell in flow["depends_on_cells"]:
                producer_step = cell_to_step.get(producer_cell)
                
                if producer_step and producer_step != consumer_step:
                    # Find the consumer step and add producer_step to its prev
                    for step in plan.steps:
                        if step.name == consumer_step:
                            if producer_step not in step.prev:
                                print(f"   Auto-adding dependency: {consumer_step} depends on {producer_step} (var data flow)")
                                step.prev.append(producer_step)
        
        return plan
