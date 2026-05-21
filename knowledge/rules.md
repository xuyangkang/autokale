# Rules

This file contains curated rules for Kale 2.0 notebook annotation.

## 1. Import Cell Placement
**Mistake**: Imports scattered across multiple cells
**Reason**: Kale requires all imports in a single cell tagged with `imports`
**Correction**: Consolidate all import statements into the first code cell and tag it `["imports"]`

## 2. Pipeline Parameters
**Mistake**: Hardcoded configuration values
**Reason**: Parameters should be exposed for pipeline runs
**Correction**: Tag the cell with parameter assignments (UPPERCASE variables) as `["pipeline-parameters"]`

## 3. Step Definition
**Mistake**: Using `block:` tags instead of `step:`
**Reason**: Kale 2.0 validates `block:` but only processes `step:` tags for step names
**Correction**: Always use `step:stepname` format for pipeline steps

## 4. Step Dependencies
**Mistake**: Steps using variables from previous cells without declaring dependencies
**Reason**: Kale needs to know data flow to marshal variables
**Correction**: Add `prev:stepname` tags to cells that depend on previous steps

## 5. Function Definitions
**Mistake**: Functions defined in the same cell as execution code
**Reason**: Functions should be reusable across steps
**Correction**: Tag cells with function definitions as `["functions"]` (placed after imports)

## 6. Data Passing
**Mistake**: Trying to explicitly marshal data
**Reason**: Kale auto-marshals variables between steps
**Correction**: Let Kale handle data passing; just declare step dependencies with `prev:`

## 7. Empty Cells
**Mistake**: Including empty or whitespace-only cells
**Reason**: Kale may fail on empty cells
**Correction**: Remove empty cells before annotation

## 8. Jupyter Magic Commands
**Mistake**: Using Jupyter magics (e.g., `%matplotlib inline`) in code cells
**Reason**: Kale parses cells as pure Python; magics cause SyntaxError
**Correction**: Remove magics; use equivalent Python code or handle plotting via savefig

## 9. Missing Pipeline Tasks
**Mistake**: No cells tagged as `step:`
**Reason**: Pipeline requires at least one task/step to compile
**Correction**: Tag execution cells with `step:stepname` to define pipeline tasks
