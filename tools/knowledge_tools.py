"""Tools for knowledge management (failure logs and rules)."""

from datetime import datetime
from pathlib import Path


FAILURE_LOG_PATH = Path("knowledge/failure_log.md")
RULES_PATH = Path("knowledge/rules.md")


def read_failure_log() -> str:
    """Read the failure log file.
    
    Returns:
        Content of failure log or empty string
    """
    if not FAILURE_LOG_PATH.exists():
        return ""
    
    with open(FAILURE_LOG_PATH, "r", encoding="utf-8") as f:
        return f.read()


def append_failure_log(
    component: str,
    error: str,
    diagnosis: str,
    traceback: str = ""
) -> str:
    """Append a failure entry to the log.
    
    Args:
        component: Which component failed
        error: Error summary
        diagnosis: CODE_MISTAKE or ENVIRONMENT_ISSUE
        traceback: Full error traceback
        
    Returns:
        Success message
    """
    # Ensure directory exists
    FAILURE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # Create header if file doesn't exist
    if not FAILURE_LOG_PATH.exists() or FAILURE_LOG_PATH.stat().st_size == 0:
        header = """# Failure Log

This file records validation failures so the annotator can learn from past mistakes.

**Do NOT manually edit this file.** The Learner agent will process entries and distill them into rules.md, then clear this log.

---

"""
        with open(FAILURE_LOG_PATH, "w", encoding="utf-8") as f:
            f.write(header)
    
    # Create entry
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"""## Failure — {timestamp}
**Component**: {component}
**Error**: {error}
**Diagnosis**: {diagnosis}
**Traceback**:
```
{traceback}
```

---

"""
    
    # Append
    with open(FAILURE_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(entry)
    
    return f"Logged failure for {component}"


def read_rules() -> str:
    """Read the rules file, initializing it if it doesn't exist.
    
    Returns:
        Content of rules
    """
    if not RULES_PATH.exists() or RULES_PATH.stat().st_size == 0:
        initialize_knowledge_base()
    
    with open(RULES_PATH, "r", encoding="utf-8") as f:
        return f.read()


def update_rules(rules_content: str) -> str:
    """Update the rules file.
    
    Args:
        rules_content: New content for rules
        
    Returns:
        Success message
    """
    RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    with open(RULES_PATH, "w", encoding="utf-8") as f:
        f.write(rules_content)
    
    return f"Updated {RULES_PATH}"


def clear_failure_log() -> str:
    """Clear the failure log after processing.
    
    Returns:
        Success message
    """
    FAILURE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    with open(FAILURE_LOG_PATH, "w", encoding="utf-8") as f:
        f.write(_get_default_failure_log_header())
    
    return "Cleared failure log"


def _get_default_failure_log_header() -> str:
    """Get default header for failure log."""
    return """# Failure Log

This file is an append-only log of pipeline validation failures. It is written by the Validator agent and read by the Learner agent.

**Do NOT manually edit this file.** The Learner agent will process entries and distill them into rules.md, then clear this log.

---

"""


def _get_default_rules_header() -> str:
    """Get default header for rules."""
    return """# Rules

This file contains curated rules distilled from validation failures.

"""


def get_kale_specific_rules() -> str:
    """Get default rules specific to Kale 2.0 annotation.
    
    Based on analysis of official Kale 2.0 examples from:
    https://github.com/kubeflow/kale/tree/main/examples
    
    Returns:
        Default rules content
    """
    return """# Rules

This file contains curated rules for Kale 2.0 notebook annotation.
Based on official Kale 2.0 examples: https://github.com/kubeflow/kale/tree/main/examples

## 1. Import Cell Placement
**Mistake**: Imports scattered across multiple cells
**Reason**: Kale requires all imports in a single cell tagged with `["imports"]` as the FIRST cell
**Correction**: Consolidate all import statements into one cell and tag it `["imports"]`
**Example**: See candies_sharing.ipynb, cifar10_classification.ipynb

## 2. Pipeline Parameters
**Mistake**: Hardcoded configuration values
**Reason**: Parameters should be exposed for pipeline runs via UPPERCASE variables
**Correction**: Tag the cell with parameter assignments (e.g., `EPOCHS = 10`, `BATCH_SIZE = 32`) as `["pipeline-parameters"]`
**Example**: candies_sharing.ipynb has `CANDIES = 20` in pipeline-parameters cell

## 3. Helper Functions
**Mistake**: Functions defined in execution cells
**Reason**: Functions should be reusable and clearly separated
**Correction**: Tag cells with function definitions as `["functions"]` (placed after imports, before steps)
**Note**: Multiple functions cells ARE allowed (see cifar10_classification.ipynb)

## 4. Step Definition - step: vs block:
**Mistake**: Confusion between step: and block: tags
**Reason**: Both work, but step: is the preferred modern syntax
**Correction**: Use `["step:stepname"]` for pipeline steps. Legacy `["block:stepname"]` still works but step: is preferred
**Examples**: candies_sharing uses step:, cifar10 uses block:, both work correctly

## 5. Step Dependencies
**Mistake**: Steps using variables from previous cells without declaring dependencies
**Reason**: Kale needs to know data flow to auto-marshal variables between steps
**Correction**: Add `["prev:stepname"]` tags to cells that depend on previous steps
**Example**: candies_sharing: `step:kid1` has `prev:sack` because kid1 uses variables from sack

## 6. Multiple prev: Dependencies
**Mistake**: Only allowing single dependency per step
**Reason**: Steps can depend on multiple previous steps (e.g., merge step)
**Correction**: Multiple `["prev:stepname"]` tags are fully supported
**Example**: titanic_dataset_ml.ipynb has results step with multiple prev: tags for parallel model steps

## 7. Skip Tag
**Mistake**: Including exploratory/visualization cells in pipeline
**Reason**: Cells with plots, debugging, exploration should not run in pipeline
**Correction**: Tag cells with `["skip"]` to exclude them from pipeline execution
**Examples**: cifar10_classification.ipynb and titanic_dataset_ml.ipynb use skip for visualization cells

## 8. Step Grouping
**Mistake**: Creating separate steps for every cell
**Reason**: Multiple consecutive cells with the same step tag get GROUPED into one logical step
**Correction**: Assign the same step name to consecutive cells that form one logical operation
**Example**: A training step might span multiple cells (setup, loop, save) all tagged `step:train`

## 9. Data Passing
**Mistake**: Trying to explicitly marshal data between steps
**Reason**: Kale auto-marshals variables based on step dependencies (prev: tags)
**Correction**: Let Kale handle data passing; just declare step dependencies with prev: tags
**Note**: Variables defined in a step are automatically available in dependent steps

## 10. Linear vs Parallel Pipelines
**Mistake**: Only supporting linear pipelines
**Reason**: Kale supports both linear and branched (parallel) pipelines
**Correction**: Design steps that can run in parallel, then merge results
**Examples**: 
  - Linear: candies_sharing (sack → kid1 → kid2 → kid3)
  - Parallel: titanic (featureengineering → [randomforest, logisticregression, ...] → results)

## 11. Kale Metadata
**Mistake**: Missing or incorrect metadata
**Reason**: Kale reads pipeline configuration from notebook metadata
**Correction**: Set these fields in metadata.kubeflow_notebook:
  - pipeline_name: Identifier for the pipeline
  - pipeline_description: Human-readable description
  - experiment_name: KFP experiment to run under
  - docker_image / base_image: Base container image (optional)
  - volumes: List of volumes to mount (optional)

## 12. Empty Cells
**Mistake**: Including empty or whitespace-only cells
**Reason**: Kale may fail or behave unexpectedly on empty cells
**Correction**: Remove empty cells before annotation, or tag them with skip

## 13. Visualization and Exploration
**Mistake**: Including matplotlib plots, data exploration in pipeline
**Reason**: Pipeline runs are headless; visualizations fail or waste resources
**Correction**: Tag visualization cells with `["skip"]`
**Examples**: cifar10_classification.ipynb skips visualization of sample images

"""


def initialize_knowledge_base() -> str:
    """Initialize knowledge base with default rules.
    
    Returns:
        Success message
    """
    # Create rules
    RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RULES_PATH, "w", encoding="utf-8") as f:
        f.write(get_kale_specific_rules())
    
    # Create empty failure log
    with open(FAILURE_LOG_PATH, "w", encoding="utf-8") as f:
        f.write(_get_default_failure_log_header())
    
    return "Initialized knowledge base with default Kale rules"
