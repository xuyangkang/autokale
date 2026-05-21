# nb2kf_cpu_kale

A multi-agent system for converting Jupyter notebooks to Kubeflow Pipelines using **Kale 2.0**.

Based on analysis of official Kale 2.0 examples: https://github.com/kubeflow/kale/tree/main/examples

## Overview

Unlike traditional approaches that generate KFP code from scratch, `nb2kf_cpu_kale` uses a **notebook annotation** approach:

1. **Analyze** the notebook structure and dependencies
2. **Annotate** cells with Kale-specific tags (`imports`, `step:`, `prev:`, etc.)
3. **Convert** using Kale CLI to generate the KFP pipeline
4. **Validate** by running on a Kubeflow cluster
5. **Learn** from failures to improve future annotations

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  1. Resolver    │────▶│ 2. Annotator    │────▶│ 3. Validator    │
│  (Dependencies) │     │ (Kale Tags)     │     │ (Run & Check)   │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                               ▲                         │
                               │                         ▼
                               │                  ┌─────────────────┐
                               └──────────────────│ 4. Learner      │
                                                  │ (Knowledge)     │
                                                  └─────────────────┘
```

### Agents

| Agent | Purpose |
|-------|---------|
| **Resolver** | Analyzes notebook, extracts dependencies, identifies framework, detects skip candidates |
| **Annotator** | Annotates cells with Kale 2.0 tags (`imports`, `step:`, `prev:`, `skip`) |
| **Validator** | Runs Kale CLI, executes pipeline on KFP, fetches logs |
| **Learner** | Distills failure logs into actionable rules |

## Kale 2.0 Annotation Reference

Based on analysis of official examples.

### Cell Tags

| Tag | Purpose | Examples |
|-----|---------|----------|
| `["imports"]` | **Single cell** with ALL import statements (must be first) | `import numpy as np` |
| `["pipeline-parameters"]` | UPPERCASE pipeline parameters | `EPOCHS = 10`, `BATCH_SIZE = 32` |
| `["functions"]` | Helper function definitions (multiple allowed) | `def preprocess(df): ...` |
| `["skip"]` | Exclude cell from pipeline | Visualization, exploration |
| `["step:NAME"]` | Define a pipeline step (PREFERRED) | `step:load_data` |
| `["block:NAME"]` | Legacy step definition (still works) | `block:train` |
| `["prev:STEPNAME"]` | Declare dependency on previous step | `prev:load_data` |

### Tag Usage Patterns

```python
# Cell 1: imports (FIRST cell, single cell only)
tags: ["imports"]
import numpy as np
import pandas as pd
import torch

# Cell 2: parameters
tags: ["pipeline-parameters"]
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# Cell 3: functions (multiple allowed)
tags: ["functions"]
def preprocess_data(df):
    return df.dropna()

def normalize(x):
    return (x - x.mean()) / x.std()

# Cell 4: skip (exploratory/visualization)
tags: ["skip"]
import matplotlib.pyplot as plt
df.hist()
plt.show()

# Cell 5: step with dependencies
tags: ["step:train", "prev:preprocess"]
model.fit(X_train, y_train, epochs=EPOCHS)
```

### Step Organization Patterns

**Linear Pipeline** (candies_sharing.ipynb):
```
imports → parameters → functions → sack → kid1 → kid2 → kid3
```

**Branched Pipeline** (titanic_dataset_ml.ipynb):
```
imports → parameters → functions → 
  loaddata → datapreprocessing → featureengineering → 
  [parallel: randomforest, logisticregression, naivebayes, svm, decisiontree] → 
  results
```

### Key Behaviors

1. **Multiple cells can share the same step tag** - They get grouped into one logical step
2. **Multiple `prev:` tags are supported** - For steps depending on multiple previous steps
3. **Both `step:` and `block:` work** - But `step:` is preferred
4. **`skip` completely excludes the cell** - Not executed in pipeline
5. **Kale auto-marshals variables** - Based on `prev:` dependency declarations

## Installation

### Prerequisites
- Python 3.11+
- uv (Python package manager)
- Kubeflow Pipelines cluster (with port-forward to localhost:8888)

### Setup

```bash
# Navigate to project
cd nb2kf_cpu_kale

# Install dependencies
uv sync
```

## Usage

The system automatically performs a pre-flight check on startup to ensure your Kubeflow cluster is reachable.

### Basic Conversion

```bash
uv run python main.py convert \
    --input notebook.ipynb \
    --output output/
```

### With Gemini (Google)

```bash
export GOOGLE_API_KEY="your-google-api-key"

uv run python main.py convert \
    --input notebook.ipynb \
    --provider gemini \
    --model gemini-2.0-flash \
    --output output/
```

### With Grok (xAI) - DEFAULT

```bash
export OPENAI_API_KEY="your-xai-api-key"

uv run python main.py convert \
    --input notebook.ipynb \
    --provider openai \
    --model grok-4-1-fast-reasoning \
    --base-url https://api.x.ai/v1 \
    --output output/
```

### With OpenAI

```bash
export OPENAI_API_KEY="your-openai-api-key"

uv run python main.py convert \
    --input notebook.ipynb \
    --provider openai \
    --model gpt-4 \
    --output output/
```

### Command Options

```
Options:
  --input, -i TEXT        Path to input .ipynb file [required]
  --output, -o TEXT       Output directory for results [default: output]
  --provider, -p TEXT     LLM provider (gemini, openai) [default: openai]
  --model, -m TEXT        Model name [default: grok-4-1-fast-reasoning]
  --api-key, -k TEXT      API key (or use env var)
  --base-url TEXT         Base URL for API (e.g., for Grok) [default: https://api.x.ai/v1]
  --kfp-host TEXT         KFP endpoint URL [default: http://127.0.0.1:8888]
  --max-iterations INT    Max annotate-validate iterations [default: 10]
  --skip-learning         Skip the learning phase
  --init-knowledge        Initialize knowledge base with defaults
  --help                  Show this message and exit
```

## How It Works

### Phase 1: Dependency Resolution

The Resolver agent:
1. Reads the notebook structure
2. Extracts code cells to a Python file
3. Scans for dependencies (imports)
4. Identifies the target framework (PyTorch, TensorFlow, etc.)
5. Analyzes code blocks for pipeline structure
6. **Detects skip candidates** (visualization, exploration cells)

### Phase 2: Annotate-Validate Loop

The system iterates up to 10 times:

1. **Annotator** reads the notebook and resolver output
2. **Annotator** uses LLM to plan pipeline steps and dependencies
3. **Annotator** creates annotated notebook with Kale tags:
   - Consolidates imports into single cell with `["imports"]`
   - Tags parameter cell with `["pipeline-parameters"]`
   - Creates functions cell(s) with `["functions"]`
   - Tags pipeline steps with `["step:name"]`
   - Adds dependencies with `["prev:stepname"]`
   - Tags exploratory cells with `["skip"]`
4. **Validator** runs Kale CLI to convert and submit pipeline
5. **Validator** polls for completion and fetches logs
6. If failed, error is logged and loop continues with feedback
7. If passed, loop exits successfully

### Phase 3: Knowledge Learning

The Learner agent:
1. Reads failure logs from validation failures
2. Analyzes patterns and classifies errors
3. Updates rules.md with new actionable rules
4. Clears failure_log.md

## Knowledge Base

The system maintains a knowledge base for continuous improvement:

### Files

- `knowledge/rules.md` - Curated rules from past failures (based on official Kale examples)
- `knowledge/failure_log.md` - Raw failure logs (auto-cleared by Learner)

### Default Rules

The system includes 13 default rules for common Kale issues:

1. Import Cell Placement - All imports in first cell
2. Pipeline Parameters - UPPERCASE for parameters
3. Helper Functions - Multiple functions cells allowed
4. Step Definition - `step:` vs `block:`
5. Step Dependencies - Using `prev:`
6. Multiple prev: Dependencies - Supported
7. Skip Tag - Excluding cells
8. Step Grouping - Multiple cells per step
9. Data Passing - Auto-marshaling
10. Linear vs Parallel Pipelines
11. Kale Metadata
12. Empty Cells
13. Visualization and Exploration

## Troubleshooting

### KFP Not Reachable

Ensure kubectl port-forward is running:

```bash
kubectl port-forward svc/ml-pipeline -n kubeflow 8888:8888
kubectl port-forward svc/minio-service -n kubeflow 9000:9000
```

### API Key Issues

Set the appropriate environment variable:
- Gemini: `GOOGLE_API_KEY`
- OpenAI/Grok: `OPENAI_API_KEY`

### Kale CLI Errors

Check Kale is installed:
```bash
uv run kale --help
```

### Pipeline Fails

Check the failure log:
```bash
cat knowledge/failure_log.md
```

Review the rules:
```bash
cat knowledge/rules.md
```

## Comparison with nb2kf_cpu

| Aspect | nb2kf_cpu | nb2kf_cpu_kale |
|--------|-----------|----------------|
| **Approach** | Generate KFP code from scratch | Annotate notebook for Kale |
| **Code Generation** | Manual @dsl.component | Kale auto-generates |
| **Data Passing** | Explicit Input[Dataset]/Output | Kale auto-marshaling |
| **Step Definition** | Manual decomposition | Kale analyzes dependencies |
| **Validation** | Compile Python + Run | Run Kale CLI |
| **Learning** | Rules from compilation/runtime | Rules from Kale execution |
| **Cell Tags** | N/A | imports, step:, prev:, skip, etc. |

## Development

### Project Structure

```
nb2kf_cpu_kale/
├── main.py                 # CLI entry point
├── pyproject.toml          # uv dependencies
├── README.md
├── core/                   # Core framework
│   ├── llm_factory.py     # LLM provider factory
│   ├── state_manager.py   # Session state
│   └── agent_runner.py    # Agent execution
├── agents/                 # Agent implementations
│   ├── resolver.py
│   ├── annotator.py
│   ├── validator.py
│   └── learner.py
├── tools/                  # Tool implementations
│   ├── notebook_tools.py
│   ├── kale_tools.py
│   ├── kfp_tools.py
│   ├── dependency_tools.py
│   └── knowledge_tools.py
└── knowledge/              # Persistent knowledge
    ├── failure_log.md
    └── rules.md
```

## References

- Kale 2.0 Examples: https://github.com/kubeflow/kale/tree/main/examples
- Kubeflow Pipelines: https://www.kubeflow.org/docs/components/pipelines/

## License

Apache 2.0
