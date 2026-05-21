"""Agent execution runner with retry logic."""

import time
from typing import Callable, Optional
from langchain_core.language_models.chat_models import BaseChatModel


class AgentRunner:
    """Runs agents with retry logic and state management."""

    def __init__(
        self,
        llm: BaseChatModel,
        max_iterations: int = 10,
        max_retries: int = 3,
        retry_delay: float = 2.0
    ):
        self.llm = llm
        self.max_iterations = max_iterations
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def run(
        self,
        agent_fn: Callable,
        prompt: str,
        state: Optional[dict] = None,
        verbose: bool = True
    ) -> dict:
        """Run an agent with the given prompt.
        
        Args:
            agent_fn: Function that takes (llm, prompt, state) and returns result
            prompt: The prompt to send to the agent
            state: Optional initial state
            verbose: Whether to print progress
            
        Returns:
            Agent result dictionary
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"Running Agent")
            print(f"{'='*60}")

        for attempt in range(self.max_retries):
            try:
                result = agent_fn(self.llm, prompt, state or {})
                
                if verbose:
                    print(f"✓ Agent completed successfully")
                
                return result
                
            except Exception as e:
                if "rate limit" in str(e).lower() or "quota" in str(e).lower():
                    if attempt < self.max_retries - 1:
                        delay = self.retry_delay * (2 ** attempt)  # Exponential backoff
                        if verbose:
                            print(f"⚠ Rate limit hit. Waiting {delay}s before retry {attempt + 1}/{self.max_retries}...")
                        time.sleep(delay)
                        continue
                
                if verbose:
                    print(f"✗ Agent failed: {e}")
                raise

        raise RuntimeError(f"Agent failed after {self.max_retries} retries")

    def run_loop(
        self,
        agent_a_fn: Callable,  # Annotator
        agent_b_fn: Callable,  # Validator
        initial_prompt: str,
        state: Optional[dict] = None,
        verbose: bool = True
    ) -> dict:
        """Run two agents in a loop (annotate → validate → feedback).
        
        Args:
            agent_a_fn: Annotator agent function
            agent_b_fn: Validator agent function
            initial_prompt: Initial prompt for annotator
            state: Shared state
            verbose: Whether to print progress
            
        Returns:
            Final result after successful validation or max iterations
        """
        state = state or {}
        current_prompt = initial_prompt

        for iteration in range(self.max_iterations):
            if verbose:
                print(f"\n{'='*60}")
                print(f"Annotate-Validate Loop - Iteration {iteration + 1}/{self.max_iterations}")
                print(f"{'='*60}")

            # Step 1: Annotate
            if verbose:
                print(f"\n📝 Running Annotator...")
            
            annotate_result = self.run(agent_a_fn, current_prompt, state, verbose=False)
            
            # Step 2: Validate
            if verbose:
                print(f"\n🔍 Running Validator...")
            
            validate_result = self.run(agent_b_fn, "Validate the annotated notebook", state, verbose=False)

            # Check result
            status = validate_result.get("status", "fail")
            
            if status == "pass":
                if verbose:
                    print(f"\n✅ Pipeline validation PASSED!")
                return {
                    "success": True,
                    "iterations": iteration + 1,
                    "annotate_result": annotate_result,
                    "validate_result": validate_result
                }
            
            # Failed - prepare feedback for next iteration
            errors = validate_result.get("errors", "Unknown error")
            
            if verbose:
                print(f"\n❌ Validation FAILED:")
                print(f"   {errors[:200]}...")
            
            # Update prompt with feedback
            current_prompt = f"""{initial_prompt}

## PREVIOUS ATTEMPT FAILED

The previous annotation failed validation. Please fix the issues below:

### Errors
{errors}

### What to Fix
1. Review the error messages carefully
2. Adjust step definitions or dependencies
3. Ensure proper data flow between steps
4. Re-annotate the notebook with fixes

Please try again with corrections.
"""
            
            # Save failure to state for learner
            if "failure_log" not in state:
                state["failure_log"] = []
            state["failure_log"].append({
                "iteration": iteration + 1,
                "errors": errors
            })

        if verbose:
            print(f"\n⚠️ Max iterations ({self.max_iterations}) reached without success")
        
        return {
            "success": False,
            "iterations": self.max_iterations,
            "final_errors": validate_result.get("errors", "Unknown")
        }
