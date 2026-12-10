"""Base ReAct agent class implementing Thought → Act → Observation pattern."""

from typing import Dict, Any, List, Optional
from datetime import datetime
import json
import re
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

Follow this format in plain text only (do NOT use native JSON tool/function calling):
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
            try:
                response = self.llm.invoke(messages)
                response_text = response.content
                thought, action, action_input = self._parse_response(response_text)
            except Exception as e:
                recovered = self._recover_native_tool_call(e)
                if recovered is not None:
                    thought, action, action_input = recovered
                    response_text = f"Thought: {thought}\nAction: {action}\nAction Input: {action_input}"
                elif self._is_tool_choice_error(e) and len(self.tools) == 1 and iteration == 0:
                    # Provider tried a native tool call without failed_generation payload; run the agent's tool directly.
                    only_tool = self.tools[0]
                    thought = f"Using {only_tool.name} directly for the task."
                    action = only_tool.name
                    action_input = task
                    response_text = f"Thought: {thought}\nAction: {action}\nAction Input: {action_input}"
                else:
                    raise
            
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
            else:
                messages.append(
                    HumanMessage(
                        content=(
                            "No tool output was returned. Either call an available tool with "
                            "`Action: <tool_name>` and `Action Input: <input>`, or conclude with "
                            "`Action: finish` and `Action Input: <final summary>`."
                        )
                    )
                )
        
        return {
            "result": all_traces[-1].get("thought", "Max iterations reached"),
            "traces": all_traces,
            "final_act": "max_iterations",
        }
    
    @staticmethod
    def _is_tool_choice_error(error: Exception) -> bool:
        """Detect Groq/Harmony 400 tool_use_failed / tool choice is none errors."""
        err_str = str(error).lower()
        return "tool_use_failed" in err_str or "tool choice is none" in err_str

    @staticmethod
    def _recover_native_tool_call(error: Exception) -> Optional[tuple[str, str, str]]:
        """Recover (thought, action, action_input) if a provider returns tool_use_failed with failed_generation."""
        body = getattr(error, "body", None)
        failed_gen = None
        if isinstance(body, dict):
            err_obj = body.get("error", body)
            if isinstance(err_obj, dict):
                failed_gen = err_obj.get("failed_generation")
        if not failed_gen:
            err_str = str(error)
            if "tool_use_failed" not in err_str and "tool choice is none" not in err_str.lower():
                return None
            # Extract balanced JSON payload after 'failed_generation': '...'
            fg_match = re.search(r"['\"]failed_generation['\"]\s*:\s*['\"](\{.*\})['\"]", err_str)
            if fg_match:
                failed_gen = fg_match.group(1)
        if not failed_gen:
            return None
        try:
            payload = json.loads(failed_gen) if isinstance(failed_gen, str) else failed_gen
            name = str(payload.get("name", "")).strip()
            args = payload.get("arguments", "")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    pass
            if isinstance(args, dict):
                if len(args) == 1:
                    arg_val = str(next(iter(args.values())))
                else:
                    arg_val = json.dumps(args)
            else:
                arg_val = str(args)
            if name:
                return (f"Calling {name} to gather information.", name, arg_val.strip())
        except Exception:
            return None
        return None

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
            # Normalize optional Markdown bold/bullet formatting around ReAct labels
            label_check = re.sub(r"^[\-\*\#\s`]+", "", line_stripped)
            label_check = re.sub(r"^([A-Za-z ]+)\*{1,2}:", r"\1:", label_check)
            line_lower = label_check.lower()

            # Stop before any hallucinated Observation section
            if line_lower.startswith("observation:"):
                break

            if line_lower.startswith("thought:"):
                section = "thought"
                content = label_check.split(":", 1)[1].strip().strip("*")
                if content:
                    thought_lines.append(content)
            elif line_lower.startswith("action input:") or line_lower.startswith("act input:"):
                section = "action_input"
                content = label_check.split(":", 1)[1].strip()
                if content.startswith("**") and not content.startswith("***"):
                    content = content[2:].strip()
                if content:
                    action_input_lines.append(content)
            elif line_lower.startswith("action:") or line_lower.startswith("act:"):
                section = "action"
                action_part = label_check.split(":", 1)[1].strip().strip("*`")
                if " " in action_part:
                    parts = action_part.split(" ", 1)
                    action = parts[0].strip().strip("*`")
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

