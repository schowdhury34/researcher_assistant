"""Base ReAct agent class implementing Thought → Act → Observation pattern."""

from typing import Dict, Any, List, Optional
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


class BaseReActAgent:
    """Base class for ReAct agents following Thought → Act → Observation pattern."""

    def __init__(
        self,
        llm: ChatOpenAI,
        system_prompt: str,
        tools: List[Any] = None,
        max_iterations: int = 5,
    ):
        """Initialize agent with LLM, prompt, and tools."""
        self.llm = llm
        self.system_prompt = system_prompt
        self.tools = tools or []
        self.max_iterations = max_iterations
        self.traces: List[Dict[str, Any]] = []
        
        self.tool_map = {tool.name: tool for tool in self.tools} if self.tools else {}

    def _execute_tool(self, tool_name: str, tool_input: Any) -> str:
        """Execute a tool and return formatted result (case-insensitive tool lookup)."""
        cleaned_name = tool_name.strip().strip("`\"'")
        tool = self.tool_map.get(cleaned_name)
        if tool is None:
            lower_map = {name.lower(): t for name, t in self.tool_map.items()}
            tool = lower_map.get(cleaned_name.lower())
        if tool is None:
            return f"Tool {tool_name} not found. Available tools: {list(self.tool_map.keys())}"
        
        try:
            if isinstance(tool_input, str):
                result = tool.invoke(tool_input)
            else:
                result = tool.invoke(tool_input)
            
            if isinstance(result, str):
                return result
            elif isinstance(result, list) and len(result) > 0:
                return "\n".join([str(item) for item in result])
            else:
                return str(result)
        except Exception as e:
            return f"Error executing {tool_name}: {str(e)}"

    def run(self, task: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Execute ReAct loop: Thought → Act → Observation."""
        context = context or {}
        
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted_system_prompt = self.system_prompt
        placeholders = {
            "{time}": current_time,
            "{task}": task,
            "{previous_findings}": str(context.get("previous_findings", "None")),
            "{previous_code}": str(context.get("previous_code", "None")),
        }
        for key, value in placeholders.items():
            if key in formatted_system_prompt:
                formatted_system_prompt = formatted_system_prompt.replace(key, value)
        
        tool_descriptions = ""
        if self.tools:
            tool_list = "\n".join([f"- {tool.name}: {tool.description}" for tool in self.tools])
            tool_descriptions = f"\n\nAvailable tools:\n{tool_list}\n\nWhen you need to use a tool, respond with:\nThought: [your reasoning]\nAction: [tool_name]\nAction Input: [input to tool]\n"
        
        system_content = f"{formatted_system_prompt}{tool_descriptions}"
        user_content = f"""Task: {task}
Context: {context}

Follow this format:
Thought: [think about what to do]
Action: [tool_name or 'finish']
Action Input: [input if using tool]

After each action, you'll receive an Observation. Continue until you have the answer, then use Action: finish."""

        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=user_content),
        ]
        all_traces = []
        
        for iteration in range(self.max_iterations):
            response = self.llm.invoke(messages)
            response_text = response.content
            
            thought, action, action_input = self._parse_response(response_text)
            
            trace = {
                "iteration": iteration + 1,
                "thought": thought,
                "act": f"{action}: {action_input}" if action_input else action,
                "observation": "",
            }
            
            observation = ""
            if action and action.lower() != "finish":
                observation = self._execute_tool(action, action_input)
                trace["observation"] = observation
            
            all_traces.append(trace)
            
            # Check for finish
            if action and action.lower() == "finish":
                if action_input and (not thought or len(action_input) > len(thought)):
                    final_answer = action_input
                else:
                    final_answer = thought or action_input or response_text
                return {
                    "result": final_answer,
                    "traces": all_traces,
                    "final_act": "finish",
                }
            
            messages.append(AIMessage(content=response_text))
            if observation:
                messages.append(HumanMessage(content=f"Observation: {observation}"))
        
        return {
            "result": all_traces[-1].get("thought", "Max iterations reached"),
            "traces": all_traces,
            "final_act": "max_iterations",
        }
    
    @staticmethod
    def _strip_code_fences(text: str) -> str:
        """Remove surrounding Markdown code fences (e.g. ```python ... ```)."""
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 2 and lines[-1].strip() == "```":
                return "\n".join(lines[1:-1]).strip()
            if len(lines) >= 2:
                return "\n".join(lines[1:]).strip()
        return stripped

    def _parse_response(self, response: str) -> tuple[str, str, str]:
        """Parse LLM response into thought, action, and action_input (supporting multi-line inputs)."""
        thought_lines: List[str] = []
        action = ""
        action_input_lines: List[str] = []
        section: Optional[str] = None

        for line in response.splitlines():
            line_stripped = line.strip()
            line_lower = line_stripped.lower()

            # Stop before any hallucinated Observation section
            if line_lower.startswith("observation:"):
                break

            if line_lower.startswith("thought:"):
                section = "thought"
                content = line.split(":", 1)[1].strip()
                if content:
                    thought_lines.append(content)
            elif line_lower.startswith("action input:") or line_lower.startswith("act input:"):
                section = "action_input"
                content = line.split(":", 1)[1].strip()
                if content:
                    action_input_lines.append(content)
            elif line_lower.startswith("action:") or line_lower.startswith("act:"):
                section = "action"
                action_part = line.split(":", 1)[1].strip()
                if " " in action_part:
                    parts = action_part.split(" ", 1)
                    action = parts[0].strip()
                    inline_input = parts[1].strip()
                    if inline_input:
                        action_input_lines.append(inline_input)
                else:
                    action = action_part
            elif section == "thought" and line_stripped:
                thought_lines.append(line_stripped)
            elif section == "action_input":
                action_input_lines.append(line)

        thought = " ".join(thought_lines).strip()
        action_input = self._strip_code_fences("\n".join(action_input_lines))
        return thought, action.strip(), action_input

