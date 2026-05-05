from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)

class Tool(ABC):
    @abstractmethod
    def name(self) -> str:
        pass
    
    @abstractmethod
    def description(self) -> str:
        pass
    
    @abstractmethod
    def execute(self, **kwargs) -> Any:
        pass

class Agent(ABC):
    def __init__(self, tools: List[Tool] = None):
        self.tools = tools or []
        self.conversation_history = []
    
    def add_tool(self, tool: Tool):
        self.tools.append(tool)
    
    def get_tool(self, name: str) -> Optional[Tool]:
        for tool in self.tools:
            if tool.name() == name:
                return tool
        return None
    
    @abstractmethod
    def run(self, query: str) -> Dict[str, Any]:
        pass
    
    def format_tools_for_prompt(self) -> str:
        tools_str = ""
        for tool in self.tools:
            tools_str += f"- {tool.name()}: {tool.description()}\n"
        return tools_str
