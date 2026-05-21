"""Tools for Kubeflow Pipelines interaction."""

import time
from typing import Optional, List
import kfp
from minio import Minio


def check_kfp_connectivity(kfp_host: str = "http://127.0.0.1:8888") -> dict:
    """Check if KFP server is reachable.
    
    Args:
        kfp_host: KFP endpoint URL
        
    Returns:
        Connectivity status
    """
    try:
        client = kfp.Client(host=kfp_host)
        # Try to get healthz
        health = client.get_kfp_healthz()
        return {
            "reachable": True,
            "health": health,
            "error": None
        }
    except Exception as e:
        return {
            "reachable": False,
            "health": None,
            "error": str(e)
        }


def poll_pipeline_status(
    run_id: str,
    kfp_host: str = "http://127.0.0.1:8888",
    timeout: int = 600,
    poll_interval: int = 10
) -> dict:
    """Poll pipeline run status until completion.
    
    Args:
        run_id: KFP run ID
        kfp_host: KFP endpoint URL
        timeout: Maximum time to wait (seconds)
        poll_interval: Seconds between polls
        
    Returns:
        Final run status
    """
    client = kfp.Client(host=kfp_host)
    
    start_time = time.time()
    last_state = None
    
    while time.time() - start_time < timeout:
        try:
            run = client.get_run(run_id)
            state = run.state
            
            if state != last_state:
                print(f"  Run state: {state}")
                last_state = state
            
            # Check terminal states
            if state in ("SUCCEEDED", "FAILED", "ERROR", "SKIPPED", "TERMINATED"):
                result = {
                    "run_id": run_id,
                    "state": state,
                    "completed": True,
                    "error": run.error if hasattr(run, "error") else None
                }
                return result
            
        except Exception as e:
            print(f"  Warning: Failed to poll status: {e}")
        
        time.sleep(poll_interval)
    
    return {
        "run_id": run_id,
        "state": last_state or "UNKNOWN",
        "completed": False,
        "error": f"Timeout after {timeout} seconds"
    }


def ensure_port_forward(port: int, service: str, namespace: str = "kubeflow") -> bool:
    """Ensure a port-forward is running for a given service."""
    import socket
    import subprocess
    import time
    
    # 1. Simple check if port is open locally
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            return True
            
    print(f"   [Port-Forward] Port {port} is closed. Restarting for {service}...")
    
    # 2. Kill existing processes on this port
    try:
        subprocess.run(["pkill", "-f", f"port-forward.*{service}"], capture_output=True)
        time.sleep(1)
    except:
        pass
        
    # 3. Start new port-forward in background
    cmd = ["kubectl", "port-forward", f"svc/{service}", "-n", namespace, f"{port}:{port}"]
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(5):
            time.sleep(1)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    return True
    except:
        pass
    return False


def extract_exception_from_logs(logs: str) -> Optional[str]:
    """Extract the last Python exception line from logs.
    
    Supports both raw tracebacks and Kale's error wrapper.
    """
    if not logs:
        return None
    import re
    # Patterns for: Standard Python Error, Kale Error: NameError, etc.
    patterns = [
        r"([A-Z][a-z]+Error:\s*.+)", 
        r"([A-Z][a-z]+Exception:\s*.+)", 
        r"Error:\s*([A-Z][a-z]+Error:\s*.+)",
        r"(Error:\s*.+)"
    ]
    lines = logs.strip().split("\n")
    # Search from bottom to top for the most recent error
    for line in reversed(lines):
        line = line.strip()
        for pattern in patterns:
            match = re.search(pattern, line)
            if match:
                # If it's a Kale error line, it might have a prefix like "2026-04-07 19:35:15 Kale jputils:338 [ERROR]"
                found = match.group(0).strip()
                if "[ERROR]" in found:
                    found = found.split("[ERROR]")[-1].strip()
                return found
    return None


def fetch_execution_logs(
    run_id: str,
    kfp_host: str = "http://127.0.0.1:8888",
    namespace: str = "kubeflow"
) -> str:
    """Fetch execution logs for a pipeline run.
    
    Tries to fetch clean executor-logs from MinIO first, then falls back to kubectl logs.
    
    Args:
        run_id: KFP run ID
        kfp_host: KFP endpoint URL
        namespace: Kubernetes namespace
        
    Returns:
        Combined logs from all pods or executor logs
    """
    # Ensure Port-Forwards are active
    ensure_port_forward(8888, "ml-pipeline")
    ensure_port_forward(9000, "minio-service")
    
    # 1. Try MinIO for clean executor logs
    print(f"   Searching for clean executor-logs in MinIO...")
    executor_logs = discover_executor_logs(run_id)
    if executor_logs:
        print(f"   ✓ Successfully fetched clean executor-logs from MinIO")
        return f"Clean Python Traceback (from KFP Executor):\n{executor_logs}"
    
    # 2. Fallback to kubectl logs
    print(f"   Warning: Executor-logs not found in MinIO, falling back to kubectl logs")
    logs = []
    
    try:
        import subprocess
        # Find pods for this run
        label_selector = f"pipeline/runid={run_id}"
        cmd = [
            "kubectl", "get", "pods", "-n", namespace,
            "-l", label_selector,
            "-o", "jsonpath={.items[*].metadata.name}"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        pod_names = result.stdout.strip().split()
        
        if not pod_names or pod_names == [""]:
            return "No pods found for this run."
        
        for pod_name in pod_names:
            if not pod_name:
                continue
            
            logs.append(f"\n=== Pod: {pod_name} ===\n")
            
            # Get main container logs
            log_cmd = [
                "kubectl", "logs", "-n", namespace, pod_name,
                "-c", "main", "--tail=500"
            ]
            
            log_result = subprocess.run(log_cmd, capture_output=True, text=True)
            
            if log_result.returncode == 0:
                logs.append(log_result.stdout)
            else:
                # Try previous container if current failed
                log_cmd.append("--previous")
                log_result = subprocess.run(log_cmd, capture_output=True, text=True)
                if log_result.returncode == 0:
                    logs.append(log_result.stdout)
                else:
                    logs.append(f"Could not fetch logs: {log_result.stderr}")
        
        return "\n".join(logs)
        
    except Exception as e:
        return f"Error fetching logs: {str(e)}"


def classify_error(error_message: str, logs: str = "") -> str:
    """Classify error as CODE_MISTAKE or ENVIRONMENT_ISSUE.
    
    Args:
        error_message: Error summary
        logs: Full execution logs
        
    Returns:
        "CODE_MISTAKE" or "ENVIRONMENT_ISSUE"
    """
    combined = (error_message + " " + logs).lower()
    
    # Code mistakes
    code_patterns = [
        "syntaxerror", "indentationerror", "nameerror", "typeerror",
        "valueerror", "runtimeerror", "attributeerror", "keyerror",
        "indexerror", "modulenotfounderror", "importerror",
        "traceback", "line ", "file \"", "failed to execute",
        "missing required argument", "unexpected keyword argument",
        "is not defined", "no module named", "not found", "invalid syntax",
        "can't find", "cannot import"
    ]
    
    # Environment issues
    env_patterns = [
        "imagepullbackoff", "crashloopbackoff", "errimagepull",
        "out of memory", "oomkilled", "evicted",
        "node affinity", "insufficient", "taint",
        "connection refused", "connection timeout", "dns error",
        "service unavailable", "internal server error", "quota"
    ]
    
    code_score = sum(1 for p in code_patterns if p in combined)
    env_score = sum(1 for p in env_patterns if p in combined)
    
    # If we see strongly python-specific strings, boost code score
    if "traceback (most recent call last)" in combined or "file \"" in combined:
        code_score += 5
    
    if env_score > code_score:
        return "ENVIRONMENT_ISSUE"
    return "CODE_MISTAKE"



def parse_run_id_from_kale_output(output: str) -> Optional[str]:
    """Extract run ID from Kale CLI output.
    
    Args:
        output: Kale CLI stdout
        
    Returns:
        Run ID or None
    """
    match = re.search(r"Run ID:\s*([a-f0-9-]+)", output)
    if match:
        return match.group(1)
    return None


def get_run_status(
    run_id: str,
    kfp_host: str = "http://127.0.0.1:8888"
) -> dict:
    """Get current status of a pipeline run.
    
    Args:
        run_id: KFP run ID
        kfp_host: KFP endpoint URL
        
    Returns:
        Run status details
    """
    try:
        client = kfp.Client(host=kfp_host)
        run = client.get_run(run_id)
        
        return {
            "run_id": run_id,
            "state": run.state,
            "name": run.run_name if hasattr(run, "run_name") else None,
            "created_at": str(run.created_at) if hasattr(run, "created_at") else None,
            "error": run.error if hasattr(run, "error") else None
        }
    except Exception as e:
        return {
            "run_id": run_id,
            "state": "ERROR",
            "error": str(e)
        }


def discover_executor_logs(run_id: str) -> Optional[str]:
    """Find and read all KFP v2 executor logs from MinIO for a run.
    
    Args:
        run_id: KFP run ID
        
    Returns:
        Combined log content if found, else None
    """
    try:
        # MinIO configuration (localhost:9000 via port-forward)
        client = Minio(
            "localhost:9000",
            access_key="minio",
            secret_key="minio123",
            secure=False
        )
        
        bucket_name = "mlpipeline"
        prefix = "v2/artifacts/"
        
        # Search for all executor-logs belonging to this run
        objects = list(client.list_objects(bucket_name, prefix=prefix, recursive=True))
        
        run_logs = []
        # Sort objects by last_modified to get temporal order if needed, 
        # but here we just collect everything for this run_id
        matching_objects = [obj for obj in objects if run_id in obj.object_name and "executor-logs" in obj.object_name]
        
        # Sort by last_modified so we get the sequence of steps
        matching_objects.sort(key=lambda o: o.last_modified if hasattr(o, "last_modified") else o.object_name)
        
        for obj in matching_objects:
            # Fetch content
            response = client.get_object(bucket_name, obj.object_name)
            try:
                content = response.read().decode("utf-8")
                # Add step header if possible
                step_name = obj.object_name.split("/")[-2] if "/" in obj.object_name else "unknown-step"
                run_logs.append(f"\n--- STEP LOG: {step_name} ---\n{content}")
            finally:
                response.close()
                response.release_conn()
        
        if not run_logs:
            return None
            
        return "\n".join(run_logs)
            
    except Exception as e:
        print(f"  Warning: MinIO log discovery failed: {e}")
        return None


