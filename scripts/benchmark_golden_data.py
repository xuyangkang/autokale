#!/usr/bin/env python3
import os
import subprocess
import time
import argparse
import json
import sys
from datetime import datetime

# Path Discovery
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Assumes script is in <root>/nb2kf_cpu/scripts/
NB2KF_ROOT = os.path.dirname(SCRIPT_DIR)
PROJECT_ROOT = os.path.dirname(NB2KF_ROOT)

# Configuration (Now Relative to NB2KF_ROOT)
DEFAULT_TOOL_PATH = os.path.join(NB2KF_ROOT, "bin/nb2kf_cpu_bin")
DEFAULT_INPUT_DIR = os.path.join(PROJECT_ROOT, "golden_data")
DEFAULT_OUTPUT_DIR = os.path.join(NB2KF_ROOT, "output")
DEFAULT_STATE_FILE = os.path.join(SCRIPT_DIR, ".benchmark_state.json")
VENV_BIN = os.path.join(NB2KF_ROOT, ".venv/bin")

DEFAULT_CLEANUP_COMMANDS = [
    ["kubectl", "delete", "pods", "-n", "kubeflow", "--field-selector", "status.phase=Succeeded"],
    ["kubectl", "delete", "pods", "-n", "kubeflow", "--field-selector", "status.phase=Failed"],
    ["kubectl", "delete", "jobs", "-n", "kubeflow", "--all"],
]

def load_state():
    """Loads the previous benchmark state from a JSON file."""
    if os.path.exists(DEFAULT_STATE_FILE):
        try:
            with open(DEFAULT_STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_state(state):
    """Saves the current benchmark state to a JSON file."""
    with open(DEFAULT_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def run_command(cmd, cwd=None):
    """Utility to run shell commands in the project's virtual environment."""
    # Inject Virtual Environment into PATH
    env = os.environ.copy()
    env["PATH"] = f"{VENV_BIN}:{env.get('PATH', '')}"
    
    try:
        # Run from the NB2KF_ROOT by default to ensure knowledge/ logs land correctly
        result = subprocess.run(cmd, env=env, cwd=cwd or NB2KF_ROOT, 
                               capture_output=True, text=True, check=True)
        return True, result.stdout, result.stderr
    except subprocess.CalledProcessError as e:
        return False, e.stdout, e.stderr

def purge_seaweedfs():
    """Purges the SeaweedFS 'mlpipeline' bucket to free up artifact storage."""
    print("🌊 Purging SeaweedFS 'mlpipeline' bucket...")
    
    # 1. Get SeaweedFS pod name
    cmd_get_pod = ["kubectl", "get", "pods", "-n", "kubeflow", "-l", "app=seaweedfs", "-o", "jsonpath={.items[0].metadata.name}"]
    success, pod_name, err = run_command(cmd_get_pod)
    
    if not success or not pod_name.strip():
        print("   [Warning] Could not find SeaweedFS pod for storage purge.")
        return

    pod_name = pod_name.strip()
    
    # 2. Delete and recreate bucket
    cmds = [
        ["kubectl", "exec", pod_name, "-n", "kubeflow", "--", "sh", "-c", "echo 's3.bucket.delete -name mlpipeline --force' | weed shell"],
        ["kubectl", "exec", pod_name, "-n", "kubeflow", "--", "sh", "-c", "echo 's3.bucket.create -name mlpipeline' | weed shell"]
    ]
    
    for cmd in cmds:
        success, out, err = run_command(cmd)
        if not success:
            print(f"   [Warning] SeaweedFS purge command failed: {err.strip()}")
    
    print("   SeaweedFS bucket purged.")

def cleanup_cluster(commands):
    """Runs a series of cleanup commands to free up storage space."""
    print("🧹 Cleaning up cluster storage...")
    for cmd in commands:
        # Filter out cases where we might need to ignore errors (e.g. no pods found)
        success, out, err = run_command(cmd)
        if not success and "No resources found" not in err:
            print(f"   [Warning] Cleanup failed for {' '.join(cmd)}: {err.strip()}")
    
    # Add SeaweedFS purge
    purge_seaweedfs()

def main():
    parser = argparse.ArgumentParser(description="Benchmark nb2kf_cpu against the golden dataset (Environment-Aware).")
    parser.add_argument("--tool", default=DEFAULT_TOOL_PATH, help="Path to nb2kf_cpu binary")
    parser.add_argument("--input", default=DEFAULT_INPUT_DIR, help="Directory containing golden notebooks")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Directory to save generated pipelines")
    parser.add_argument("--skip-cleanup", action="store_true", help="Skip cluster cleanup between runs")
    parser.add_argument("--resume", "-r", action="store_true", help="Resume from the last successful notebook")
    parser.add_argument("--reset", action="store_true", help="Clear the benchmark state and start fresh")
    args = parser.parse_args()

    # Absolute paths required for running in different CWD
    args.tool = os.path.abspath(args.tool)
    args.input = os.path.abspath(args.input)
    args.output = os.path.abspath(args.output)

    # Handle state reset
    if args.reset and os.path.exists(DEFAULT_STATE_FILE):
        os.remove(DEFAULT_STATE_FILE)
        print("🔄 Benchmark state has been reset.")

    # Ensure output directory exists
    os.makedirs(args.output, exist_ok=True)

    # Load state
    state = load_state()

    # Get list of notebooks
    notebooks = sorted([f for f in os.listdir(args.input) if f.endswith(".ipynb")])
    if not notebooks:
        print(f"❌ No notebooks found in {args.input}")
        return

    results = []
    total_start_time = time.time()

    print(f"🚀 Starting benchmark on {len(notebooks)} notebooks (Module-Aware)...")
    print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🐍 Environment: {VENV_BIN}")
    
    if "GOOGLE_API_KEY" not in os.environ:
        print("⚠️  Warning: GOOGLE_API_KEY environment variable is not set.")
    
    if args.resume:
        print("⏩ Resume mode enabled. Skipping already successful notebooks.")
    
    print("-" * 60)

    for idx, nb in enumerate(notebooks, 1):
        # Resume Check
        if args.resume and state.get(nb, {}).get("status") == "✅ SUCCESS":
            print(f"[{idx}/{len(notebooks)}] Skipping: {nb} (Already completed)")
            results.append({
                "name": nb,
                "status": "⏩ SKIPPED",
                "duration": state[nb].get("duration", "N/A"),
                "error": ""
            })
            continue

        nb_path = os.path.join(args.input, nb)
        out_name = nb.replace(".ipynb", "_pipeline.py")
        out_path = os.path.join(args.output, out_name)

        print(f"[{idx}/{len(notebooks)}] Processing: {nb}...")
        
        # Run conversion in the target CWD
        cmd = [args.tool, "-input", nb_path, "-output", out_path]
        start_time = time.time()
        success, stdout, stderr = run_command(cmd, cwd=NB2KF_ROOT)
        duration = time.time() - start_time

        status = "✅ SUCCESS" if success else "❌ FAILED"
        result_entry = {
            "name": nb,
            "status": status,
            "duration": f"{duration:.2f}s",
            "error": stderr.strip() if not success else ""
        }
        results.append(result_entry)
        
        # Update state
        state[nb] = {
            "status": status,
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "duration": f"{duration:.2f}s",
            "error": result_entry["error"]
        }
        save_state(state)

        print(f"   Status: {status} ({duration:.2f}s)")
        
        if not success:
            print(f"   Error: {stderr.strip()}")

        # Cleanup unless skipped
        if not args.skip_cleanup:
            cleanup_cluster(DEFAULT_CLEANUP_COMMANDS)

    # Final Summary Report
    total_duration = time.time() - total_start_time
    success_count = sum(1 for r in results if "SUCCESS" in r["status"])
    skipped_count = sum(1 for r in results if "SKIPPED" in r["status"])
    
    print("\n" + "=" * 60)
    print("📊 BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"{'Notebook':<45} | {'Status':<10} | {'Time':<8}")
    print("-" * 60)
    for r in results:
        print(f"{r['name']:<45} | {r['status']:<10} | {r['duration']:<8}")
    
    print("-" * 60)
    print(f"Total Time: {total_duration/60:.2f} minutes")
    print(f"Success/Skipped: {success_count}/{skipped_count} of {len(notebooks)}")
    print("=" * 60)

if __name__ == "__main__":
    main()
