#!/usr/bin/env python3
"""nb2kf_cpu_kale: Multi-agent system for converting notebooks to KFP using Kale 2.0."""

import os
import sys
import subprocess
from typing import Optional

import typer
from typing_extensions import Annotated

from core.llm_factory import LLMFactory
from core.state_manager import StateManager
from core.agent_runner import AgentRunner
from agents.resolver import ResolverAgent
from agents.annotator import AnnotatorAgent
from agents.validator import ValidatorAgent
from agents.learner import LearnerAgent
from tools.knowledge_tools import read_rules
from tools.kfp_tools import check_kfp_connectivity

app = typer.Typer(
    name="nb2kf-cpu-kale",
    help="Convert Jupyter notebooks to Kubeflow Pipelines using Kale 2.0",
    add_completion=False
)


def run_preflight_check(kfp_host: str) -> None:
    """Run mandatory pre-flight checks before conversion."""
    print("\n🔍 Running Pre-flight Checks")
    print("="*60)
    
    # 0. Check Kale CLI and Version
    print("   Checking Kale CLI and Version...")
    try:
        import kale
        kale_version = getattr(kale, "__version__", "unknown")
        print(f"   ✅ Kale library ready ({kale_version})")
        
        # Verify it's 2.0+
        if not (kale_version.startswith("2.") or "2.0.0" in kale_version):
            print(f"   ⚠️ WARNING: Kale version {kale_version} detected. Kale 2.0 is highly recommended.")
            
        # Verify CLI is in PATH
        result = subprocess.run(["which", "kale"], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"   ✅ Kale CLI found in PATH: {result.stdout.strip()}")
        else:
            print(f"   ❌ Kale CLI NOT found in PATH")
            print("   Ensure you are using the correct virtual environment or installed from source.")
            raise Exception("Kale CLI not found")
            
    except Exception as e:
        print(f"   ❌ Kale environment error: {e}")
        print("\n   ACTION REQUIRED:")
        print("   Kale 2.0 is required. Install it from the local source:")
        print("   cd kale && SKIP_JUPYTER_BUILDER=1 uv sync --all-extras --dev")
        raise typer.Exit(1)
    
    # 1. Check KFP Connectivity
    print(f"   Checking KFP connectivity at {kfp_host}...")
    connectivity = check_kfp_connectivity(kfp_host)
    if connectivity["reachable"]:
        print(f"   ✅ KFP is reachable")
    else:
        print(f"   ❌ KFP is NOT reachable: {connectivity.get('error')}")
        print("\n   ACTION REQUIRED:")
        print("   Ensure your kubectl port-forward is running:")
        print(f"   kubectl port-forward svc/ml-pipeline -n kubeflow 8888:8888")
        raise typer.Exit(1)
    
    # 2. Check Knowledge Base
    print("   Checking Knowledge Base...")
    try:
        rules = read_rules()
        print(f"   ✅ Knowledge Base ready ({len(rules)} bytes)")
    except Exception as e:
        print(f"   ❌ Knowledge Base error: {e}")
        raise typer.Exit(1)
    
    print("="*60)
    print("✅ All systems go!\n")


def run_resolver_phase(
    llm,
    notebook_path: str,
    state: StateManager
) -> dict:
    """Run the dependency resolver phase."""
    print("\n" + "="*60)
    print("PHASE 1: Dependency Resolution")
    print("="*60)
    
    resolver = ResolverAgent(llm)
    result = resolver.run(notebook_path, state=state.get_all())
    
    # Save to state
    state.set("resolver_output", result)
    state.set("notebook_path", notebook_path)
    
    return result


def run_annotate_validate_loop(
    llm,
    notebook_path: str,
    resolver_output: dict,
    kfp_host: str,
    state: StateManager,
    max_iterations: int = 10
) -> dict:
    """Run the annotate-validate loop."""
    print("\n" + "="*60)
    print("PHASE 2: Annotate-Validate Loop")
    print("="*60)
    
    runner = AgentRunner(llm, max_iterations=max_iterations)
    
    annotator = AnnotatorAgent(llm)
    validator = ValidatorAgent(llm)
    
    # Initial annotation
    iteration = 0
    current_annotator_result = None
    
    while iteration < max_iterations:
        iteration += 1
        print(f"\n{'='*60}")
        print(f"Iteration {iteration}/{max_iterations}")
        print(f"{'='*60}")
        
        # Annotate
        print("\n📝 Step 1: Annotation")
        try:
            annotator_result = annotator.run(
                notebook_path=notebook_path,
                resolver_output=resolver_output,
                state=state.get_all()
            )
            current_annotator_result = annotator_result
            state.set(f"annotation_iter_{iteration}", annotator_result)
        except Exception as e:
            print(f"   ✗ Annotation failed: {e}")
            state.append("failure_log", {
                "iteration": iteration,
                "phase": "annotation",
                "error": str(e)
            })
            continue
        
        # Validate
        print("\n🔍 Step 2: Validation")
        try:
            validator_result = validator.run(
                annotated_notebook_path=annotator_result["annotated_notebook_path"],
                kfp_host=kfp_host,
                state=state.get_all(),
                timeout=600
            )
            state.set(f"validation_iter_{iteration}", validator_result)
        except Exception as e:
            print(f"   ✗ Validation failed: {e}")
            validator_result = {
                "status": "fail",
                "error": str(e),
                "diagnosis": "ENVIRONMENT_ISSUE"
            }
            state.set(f"validation_iter_{iteration}", validator_result)
        
        # Check result
        if validator_result["status"] == "pass":
            print(f"\n✅ Pipeline validation PASSED after {iteration} iteration(s)!")
            return {
                "success": True,
                "iterations": iteration,
                "annotator_result": annotator_result,
                "validator_result": validator_result
            }
        
        # Failed - prepare for next iteration
        errors = validator_result.get("error", "Unknown error")
        diagnosis = validator_result.get("diagnosis", "CODE_MISTAKE")
        
        print(f"\n❌ Validation FAILED ({diagnosis}):")
        print(f"   {errors[:200]}...")
        
        # If environment issue, don't retry (unless it looks like a fixable code mistake)
        if diagnosis == "ENVIRONMENT_ISSUE":
            # Heuristic override: if the error message strongly smells like a Python error,
            # it might be misclassified. Allow one retry.
            is_likely_code = any(p in errors.lower() for p in ["is not defined", "no module named", "not found", "syntaxerror"])
            if is_likely_code and iteration < 2:
                print(f"\n⚠️ Environment issue detected, but message suggests a fixable code mistake. Retrying once...")
            else:
                print(f"\n⚠️ Environment issue detected, stopping retries")
                return {
                    "success": False,
                    "iterations": iteration,
                    "error": errors,
                    "diagnosis": diagnosis,
                    "annotator_result": annotator_result,
                    "validator_result": validator_result
                }

        
        # Update resolver output with feedback for next iteration
        if "feedback" not in resolver_output:
            resolver_output["feedback"] = []
        
        resolver_output["feedback"].append({
            "iteration": iteration,
            "errors": errors,
            "logs": validator_result.get("logs", "")[:1000]
        })
    
    print(f"\n⚠️ Max iterations ({max_iterations}) reached without success")
    return {
        "success": False,
        "iterations": max_iterations,
        "error": "Max iterations reached",
        "annotator_result": current_annotator_result,
        "validator_result": validator_result if 'validator_result' in locals() else None
    }


def run_learning_phase(llm, state: StateManager) -> dict:
    """Run the knowledge learning phase."""
    print("\n" + "="*60)
    print("PHASE 3: Knowledge Learning")
    print("="*60)
    
    learner = LearnerAgent(llm)
    result = learner.run(state=state.get_all())
    
    return result


@app.command()
def convert(
    input: Annotated[str, typer.Option("--input", "-i", help="Path to input .ipynb file")],
    output: Annotated[str, typer.Option("--output", "-o", help="Output directory for results")] = "output",
    provider: Annotated[str, typer.Option("--provider", "-p", help="LLM provider (gemini, openai)")] = "openai",
    model: Annotated[str, typer.Option("--model", "-m", help="Model name")] = "grok-4-1-fast-reasoning",
    api_key: Annotated[Optional[str], typer.Option("--api-key", "-k", help="API key (or use env var)")] = None,
    base_url: Annotated[Optional[str], typer.Option("--base-url", help="Base URL for API (e.g., for Grok)")] = "https://api.x.ai/v1",
    kfp_host: Annotated[str, typer.Option("--kfp-host", help="KFP endpoint URL")] = "http://127.0.0.1:8888",
    max_iterations: Annotated[int, typer.Option("--max-iterations", help="Max annotate-validate iterations")] = 10,
    skip_learning: Annotated[bool, typer.Option("--skip-learning", help="Skip the learning phase")] = False,
):
    """Convert a Jupyter notebook to a Kubeflow Pipeline using Kale 2.0."""
    
    print("\n" + "="*70)
    print("  nb2kf_cpu_kale - Kale 2.0 Notebook to Kubeflow Pipeline Converter")
    print("="*70)
    
    # Validate input
    if not os.path.exists(input):
        typer.echo(f"Error: Input file not found: {input}", err=True)
        raise typer.Exit(1)
    
    if not input.endswith(".ipynb"):
        typer.echo(f"Error: Input must be a .ipynb file: {input}", err=True)
        raise typer.Exit(1)
    
    # Run pre-flight check
    run_preflight_check(kfp_host)
    
    # Create output directory
    os.makedirs(output, exist_ok=True)
    
    # Initialize LLM
    print(f"\nInitializing LLM (provider={provider}, model={model})...")
    try:
        llm = LLMFactory.create(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url
        )
        print("  ✓ LLM initialized")
    except Exception as e:
        typer.echo(f"Error initializing LLM: {e}", err=True)
        raise typer.Exit(1)
    
    # Initialize state
    state = StateManager(session_id="main")
    state.set("output_dir", output)
    
    try:
        # Phase 1: Dependency Resolution
        resolver_result = run_resolver_phase(llm, input, state)
        
        # Phase 2: Annotate-Validate Loop
        loop_result = run_annotate_validate_loop(
            llm=llm,
            notebook_path=input,
            resolver_output=resolver_result,
            kfp_host=kfp_host,
            state=state,
            max_iterations=max_iterations
        )
        
        # Save results
        if loop_result.get("success"):
            # Copy annotated notebook to output
            import shutil
            annotated_path = loop_result["annotator_result"]["annotated_notebook_path"]
            output_notebook = os.path.join(output, os.path.basename(annotated_path))
            shutil.copy(annotated_path, output_notebook)
            
            print(f"\n✅ Conversion successful!")
            print(f"   Annotated notebook: {output_notebook}")
            
            if loop_result["validator_result"].get("run_id"):
                print(f"   Pipeline run ID: {loop_result['validator_result']['run_id']}")
        else:
            print(f"\n❌ Conversion failed after {loop_result['iterations']} iteration(s)")
            print(f"   Error: {loop_result.get('error', 'Unknown error')}")
        
        # Phase 3: Learning (if not skipped)
        if not skip_learning:
            learning_result = run_learning_phase(llm, state)
            print(f"\n📚 Learning: Processed {learning_result.get('processed', 0)} failure(s)")
        
        # Persist state
        state.persist()
        
        # Final summary
        print("\n" + "="*70)
        print("  Conversion Complete")
        print("="*70)
        print(f"  Input:  {input}")
        print(f"  Output: {output}")
        print(f"  Iterations: {loop_result['iterations']}")
        print(f"  Success: {'✅ Yes' if loop_result['success'] else '❌ No'}")
        
        if loop_result['success']:
            raise typer.Exit(0)
        else:
            raise typer.Exit(1)
            
    except Exception as e:
        typer.echo(f"\nFatal error: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def validate(
    notebook: Annotated[str, typer.Argument(help="Path to annotated notebook")],
    kfp_host: Annotated[str, typer.Option("--kfp-host", help="KFP endpoint URL")] = "http://127.0.0.1:8888",
    timeout: Annotated[int, typer.Option("--timeout", help="Timeout in seconds")] = 600,
):
    """Validate an already-annotated notebook by running it on KFP."""
    
    if not os.path.exists(notebook):
        typer.echo(f"Error: Notebook not found: {notebook}", err=True)
        raise typer.Exit(1)
    
    print(f"Validating: {notebook}")
    
    # Use placeholder LLM (not needed for validation)
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key="dummy")
    
    validator = ValidatorAgent(llm)
    result = validator.run(
        annotated_notebook_path=notebook,
        kfp_host=kfp_host,
        timeout=timeout
    )
    
    if result["status"] == "pass":
        print("\n✅ Validation PASSED")
        raise typer.Exit(0)
    else:
        print(f"\n❌ Validation FAILED")
        print(f"   Error: {result.get('error', 'Unknown')}")
        raise typer.Exit(1)


def main():
    """Entry point."""
    app()


if __name__ == "__main__":
    main()
