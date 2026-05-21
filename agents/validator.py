"""Pipeline Validator Agent - Uses Structured Output Only."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage

from tools.kale_tools import run_kale_cli
from tools.kfp_tools import (
    poll_pipeline_status,
    fetch_execution_logs,
    classify_error,
    check_kfp_connectivity
)
from tools.knowledge_tools import append_failure_log
from core.structured_output import ValidationReport, get_validation_llm


VALIDATOR_INSTRUCTION = """You are a Kubeflow Pipeline Validator agent.

Your mission is to execute Kale-converted pipelines, analyze any failures, and provide structured validation reports.

VALIDATION PROCESS:
1. Check KFP connectivity
2. Run Kale CLI to convert and submit the annotated notebook
3. Poll for pipeline completion
4. Fetch execution logs if failed
5. Classify errors (CODE_MISTAKE vs ENVIRONMENT_ISSUE)
6. Provide fix suggestions

ERROR CLASSIFICATION:
- CODE_MISTAKE: Python errors (SyntaxError, NameError, ImportError, etc.). 
  IMPORTANT: Missing imports ("no module named X"), name errors ("is not defined"), and missing dependencies ARE CODE_MISTAKES because the agent can fix them by updating code tags or informing the resolver.
- ENVIRONMENT_ISSUE: Infrastructure problems (ImagePullBackOff, out of memory, GPU quota, K8s resources, connectivity). These are issues the agent CANNOT fix by changing code.

RETURN YOUR REPORT AS STRUCTURED DATA matching the ValidationReport schema.
"""



class ValidatorAgent:
    """Agent for validating Kale pipelines using structured output."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.structured_llm = get_validation_llm(llm)

    def run(
        self,
        annotated_notebook_path: str,
        kfp_host: str = "http://127.0.0.1:8888",
        state: dict = None,
        timeout: int = 600
    ) -> dict:
        """Run the validator with structured output.
        
        Args:
            annotated_notebook_path: Path to annotated notebook
            kfp_host: KFP endpoint URL
            state: Optional shared state
            timeout: Maximum time to wait for pipeline
            
        Returns:
            Validation result dictionary
        """
        print(f"\n🔍 Validating annotated notebook")
        
        # Check KFP connectivity
        connectivity = check_kfp_connectivity(kfp_host)
        if not connectivity["reachable"]:
            error_msg = f"KFP not reachable: {connectivity.get('error', 'Unknown error')}"
            print(f"   ✗ {error_msg}")
            return {
                "status": "fail",
                "error": error_msg,
                "diagnosis": "ENVIRONMENT_ISSUE",
                "run_id": None,
                "logs": ""
            }
        
        print(f"   ✓ KFP reachable")
        
        # Run Kale CLI
        print(f"   Running Kale CLI...")
        kale_result = run_kale_cli(
            notebook_path=annotated_notebook_path,
            kfp_host=kfp_host,
            run_pipeline=True
        )
        
        # Handle Kale CLI failure
        if not kale_result["success"]:
            error = kale_result.get("error", "Unknown Kale CLI error")
            stderr = kale_result.get("stderr", "")
            stdout = kale_result.get("stdout", "")
            
            print(f"   ✗ Kale CLI failed: {error}")
            if stderr:
                print(f"   Detailed stderr:\n{stderr[-500:]}\n")
            
            # Create structured report for CLI failure
            # Use stderr for logs/traceback analysis
            report = self._analyze_failure(
                component="kale_cli",
                error=error,
                logs=stderr if stderr else stdout,
                context="Kale CLI failed to convert or submit notebook. Check for syntax errors in annotated cells."
            )
            
            # Log failure
            append_failure_log(
                component=report.component,
                error=report.error,
                diagnosis=report.diagnosis,
                traceback=stderr[:3000] if stderr else stdout[:3000]
            )
            
            return {
                "status": report.status,
                "error": report.error,
                "diagnosis": report.diagnosis,
                "fix_suggestion": report.fix_suggestion,
                "run_id": None,
                "logs": stderr
            }
        
        print(f"   ✓ Kale CLI completed")
        
        # Extract run ID
        run_id = kale_result.get("run_id")
        if not run_id:
            # If we expected a run but didn't get an ID, it's a failure in our monitoring
            print(f"   ❌ Pipeline submitted but Run ID not found in logs!")
            return {
                "status": "fail",
                "error": "Pipeline submitted but Run ID not found in logs. Cannot monitor execution.",
                "diagnosis": "ENVIRONMENT_ISSUE",
                "run_id": None,
                "logs": kale_result.get("stdout", "") + "\n" + kale_result.get("stderr", "")
            }
        
        print(f"   Pipeline run ID: {run_id}")
        
        # Poll for completion
        print(f"   Polling for completion (timeout: {timeout}s)...")
        poll_result = poll_pipeline_status(
            run_id=run_id,
            kfp_host=kfp_host,
            timeout=timeout,
            poll_interval=10
        )
        
        final_state = poll_result.get("state", "UNKNOWN")
        print(f"   Final state: {final_state}")
        
        # Handle success
        if final_state == "SUCCEEDED":
            print(f"   ✅ Pipeline SUCCEEDED!")
            return {
                "status": "pass",
                "run_id": run_id,
                "state": final_state,
                "pipeline_id": kale_result.get("pipeline_id")
            }
        
        # Handle failure - fetch logs and analyze
        # Stabilization Wait: Give KFP/MinIO time to sync logs
        print(f"   Run {final_state}: Waiting 5s for logs to sync...")
        time.sleep(5)
        
        print(f"   Fetching execution logs...")
        logs = fetch_execution_logs(run_id, kfp_host)
        error = poll_result.get("error", f"Pipeline ended with state: {final_state}")
        
        # Analyze failure with structured LLM
        report = self._analyze_failure(
            component=f"pipeline_{final_state}",
            error=error,
            logs=logs,
            context=f"Pipeline run failed with state: {final_state}"
        )
        
        # Log failure
        append_failure_log(
            component=report.component,
            error=report.error,
            diagnosis=report.diagnosis,
            traceback=logs[:3000]
        )
        
        return {
            "status": report.status,
            "run_id": run_id,
            "state": final_state,
            "error": report.error,
            "diagnosis": report.diagnosis,
            "fix_suggestion": report.fix_suggestion,
            "logs": logs[:5000]
        }

    def _analyze_failure(
        self,
        component: str,
        error: str,
        logs: str,
        context: str
    ) -> ValidationReport:
        """Analyze failure using structured LLM output and smart log extraction.
        
        This method strictly prioritizes the Python exception found in the logs
        over the provided generic 'error' summary.
        """
        # Scrub logs to find the actual error root cause
        relevant_logs = extract_relevant_logs(logs, max_chars=4000)
        
        # Extract specific exception from logs to override stale summaries
        log_exception = extract_exception_from_logs(logs)
        if log_exception:
            print(f"   ✓ Extracted specific exception from logs: {log_exception}")
            error = log_exception

        prompt = f"""Analyze this pipeline failure and provide structured report.

COMPONENT: {component}
CONTEXT: {context}
ERROR SUMMARY: {error}

EXTRACTED LOGS (High-signal window):
{relevant_logs}

DIAGNOSIS INSTRUCTIONS:
1. Scan the logs specifically for Python Tracebacks, NameErrors, or ImportErrors.
2. If any Python error is found in the logs, classify this as CODE_MISTAKE even if the cluster reported an infrastructure fallback.
3. If the provided ERROR SUMMARY conflicts with the EXTRACTED LOGS, ALWAYS trust the LOGS as the source of truth.
4. If no Python error is found and the logs show cluster-level failures (ImagePull, OOM, Connectivity), classify as ENVIRONMENT_ISSUE.

Return structured ValidationReport with:
- status: "fail"
- error: Concise summary of the root cause (PREFER the exception from logs)
- diagnosis: CODE_MISTAKE or ENVIRONMENT_ISSUE
- component: Component that failed
- fix_suggestion: Actionable steps to fix this
"""

        try:
            report: ValidationReport = self.structured_llm.invoke([
                SystemMessage(content=VALIDATOR_INSTRUCTION),
                HumanMessage(content=prompt)
            ])
            return report
            
        except Exception as e:
            print(f"   Warning: Structured analysis failed ({e}), using heuristic")
            
            # Heuristic classification
            diagnosis = classify_error(error, logs)
            
            return ValidationReport(
                status="fail",
                error=error[:500],
                diagnosis=diagnosis,
                component=component,
                fix_suggestion="Review logs and fix the identified issue"
            )
