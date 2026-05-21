"""Knowledge Learner Agent - Uses Structured Output Only."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage

from tools.knowledge_tools import (
    read_failure_log,
    read_rules,
    update_rules,
    clear_failure_log
)
from core.structured_output import LearningResult, get_learning_llm


LEARNER_INSTRUCTION = """You are a Knowledge Curator agent for a Kale 2.0 Notebook Annotation system.

Your job is to read raw failure logs and distill them into concise, actionable rules.

PROCESS:
1. Read failure_log.md (raw failure entries)
2. Read rules.md (existing curated rules)
3. Analyze each failure:
   - If NEW class of bug: Add a concise rule
   - If DUPLICATE of existing rule: Skip
   - If CONTRADICTS existing rule: Update the rule
   - If ENVIRONMENT_ISSUE: Do NOT add a rule
4. Update rules.md with new/changed rules
5. Return summary of changes

RULE FORMAT:
## N. Rule Title
**Mistake**: Description of the error pattern
**Reason**: Why it happens (optional)
**Correction**: How to fix it

GUIDELINES:
- Keep total rules under 100 lines
- One rule = one class of bug
- Python Tracebacks are ALWAYS CODE_MISTAKEs
- Never classify tracebacks as environment issues
- Merge related rules if needed

RETURN YOUR RESULT AS STRUCTURED DATA matching the LearningResult schema.
"""


class LearnerAgent:
    """Agent for distilling knowledge using structured output only."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.structured_llm = get_learning_llm(llm)

    def run(self, state: dict = None) -> dict:
        """Run the learner agent with structured output.
        
        Args:
            state: Optional shared state
            
        Returns:
            Learning result dictionary
        """
        print(f"\n📚 Learning from failures")
        
        # Read failure log
        failure_log = read_failure_log()
        
        if not failure_log or "## Failure" not in failure_log:
            print(f"   No failures to process")
            return {"processed": 0, "message": "No failures to process"}
        
        print(f"   Read failure log ({len(failure_log)} chars)")
        
        # Read existing rules
        existing_rules = read_rules()
        print(f"   Read existing rules ({len(existing_rules)} chars)")
        
        # Process with structured LLM
        result = self._process_failures(failure_log, existing_rules)
        
        # Update rules
        update_rules(result.content)
        print(f"   ✓ Updated rules: {result.new_rules_count} new, {result.updated_rules_count} updated")
        
        # Clear failure log
        clear_failure_log()
        print(f"   ✓ Cleared failure log")
        
        return {
            "processed": result.num_failures,
            "new_rules": result.new_rules_count,
            "updated_rules": result.updated_rules_count,
            "summary": result.summary
        }

    def _process_failures(self, failure_log: str, existing_rules: str) -> LearningResult:
        """Process failures using structured LLM output.
        
        Args:
            failure_log: Raw failure log
            existing_rules: Existing rules content
            
        Returns:
            LearningResult structured object
        """
        prompt = f"""Process these failures and update rules.

EXISTING RULES:
{existing_rules[:2500]}

FAILURE LOG:
{failure_log[:3500]}

Your task:
1. Count the number of unique failures
2. For each failure: add new rule, update existing, or skip
3. Generate complete updated rules.md content
4. Summarize what you did

Return structured data with:
- content: Complete rules.md
- summary: Brief summary
- num_failures: Number processed
- new_rules_count: New rules added
- updated_rules_count: Rules updated
"""

        try:
            result: LearningResult = self.structured_llm.invoke([
                SystemMessage(content=LEARNER_INSTRUCTION),
                HumanMessage(content=prompt)
            ])
            
            return result
            
        except Exception as e:
            print(f"   Error in structured output: {e}")
            print(f"   Keeping existing rules")
            
            # Return unchanged
            return LearningResult(
                content=existing_rules,
                summary=f"Processing failed: {e}. Rules unchanged.",
                num_failures=0,
                new_rules_count=0,
                updated_rules_count=0
            )
