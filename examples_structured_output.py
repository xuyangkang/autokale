"""Example: Using structured output with LangChain."""

import sys
sys.path.insert(0, '.')

from core.llm_factory import LLMFactory
from core.structured_output import (
    StepPlan,
    LLMAnalysis,
    get_step_plan_llm,
    get_analysis_llm
)


def example_step_plan():
    """Example: Get structured step plan from LLM."""
    
    # Initialize LLM
    llm = LLMFactory.create(
        provider="gemini",
        model="gemini-2.0-flash",
        api_key="your-api-key"  # or use env var
    )
    
    # Wrap with structured output
    structured_llm = get_step_plan_llm(llm)
    
    # Prompt
    prompt = """Analyze this notebook and create a Kale 2.0 annotation plan.

Notebook has 8 code cells:
- Cell 0: import pandas, numpy
- Cell 1: import matplotlib (visualization)
- Cell 2: EPOCHS = 10, BATCH_SIZE = 32
- Cell 3: def preprocess(df): return df.dropna()
- Cell 4: data = load_data()  # data loading
- Cell 5: df.head(), df.plot()  # exploration
- Cell 6: X, y = preprocess(data)  # preprocessing
- Cell 7: model.fit(X, y, epochs=EPOCHS)  # training

Determine:
1. Imports to consolidate
2. Parameters
3. Functions
4. Steps with dependencies
5. Cells to skip
"""
    
    # Get structured output directly as Pydantic object
    result: StepPlan = structured_llm.invoke(prompt)
    
    print("Structured Output (StepPlan):")
    print(f"  Pipeline name: {result.kale_metadata.pipeline_name}")
    print(f"  Imports: {result.imports}")
    print(f"  Parameters: {[p.name for p in result.parameters]}")
    print(f"  Functions: {result.functions}")
    print(f"  Steps:")
    for step in result.steps:
        print(f"    - {step.name}: cells {step.cell_indices}, prev: {step.prev}")
    print(f"  Skip indices: {result.skip_indices}")
    
    return result


def example_analysis():
    """Example: Get structured analysis from LLM."""
    
    llm = LLMFactory.create(provider="gemini", model="gemini-2.0-flash")
    structured_llm = get_analysis_llm(llm)
    
    prompt = """Analyze this notebook:

Dependencies detected: numpy, pandas, matplotlib, torch
Code cells: 12 total
- Multiple visualization cells with plt.show()
- PyTorch model training code
- Data exploration with .head() and .describe()

Provide analysis."""
    
    result: LLMAnalysis = structured_llm.invoke(prompt)
    
    print("\nStructured Output (LLMAnalysis):")
    print(f"  Purpose: {result.purpose}")
    print(f"  Framework confirmed: {result.framework_confirmed}")
    print(f"  Missing dependencies: {result.missing_dependencies}")
    print(f"  Skip indices: {result.confirmed_skip_indices}")
    print(f"  Suggested steps: {result.suggested_step_names}")
    
    return result


# Alternative: Manual parsing with PydanticOutputParser
def example_manual_parsing():
    """Example using PydanticOutputParser (fallback method)."""
    
    from langchain_core.output_parsers import PydanticOutputParser
    from langchain_core.prompts import PromptTemplate
    
    llm = LLMFactory.create(provider="gemini", model="gemini-2.0-flash")
    
    # Create parser
    parser = PydanticOutputParser(pydantic_object=StepPlan)
    
    # Create prompt with format instructions
    prompt_template = PromptTemplate(
        template="""Analyze this notebook and create a Kale 2.0 annotation plan.

{format_instructions}

Notebook analysis:
{notebook_info}
""",
        input_variables=["notebook_info"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    
    # Chain
    chain = prompt_template | llm | parser
    
    # Invoke
    result = chain.invoke({
        "notebook_info": "Notebook has 8 code cells with imports, parameters, functions, and training code."
    })
    
    print("\nManual Parsing Result:")
    print(f"  Steps: {[s.name for s in result.steps]}")
    
    return result


if __name__ == "__main__":
    print("="*60)
    print("LangChain Structured Output Examples")
    print("="*60)
    
    # Note: These examples require a valid API key to run
    print("\nExample functions defined:")
    print("  - example_step_plan(): Get structured StepPlan")
    print("  - example_analysis(): Get structured LLMAnalysis")
    print("  - example_manual_parsing(): Using PydanticOutputParser")
    
    print("\nTo run, set your API key and call one of the functions above.")
