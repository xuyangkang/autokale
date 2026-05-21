"""Session state management for agent workflows."""

import json
from typing import Any, Optional
from pathlib import Path


class StateManager:
    """Manages session state across agent executions."""

    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self._state: dict[str, Any] = {}
        self._persist_path = Path(f".tmp/state_{session_id}.json")

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from state."""
        return self._state.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Set a value in state."""
        self._state[key] = value

    def update(self, updates: dict[str, Any]) -> None:
        """Update multiple values in state."""
        self._state.update(updates)

    def append(self, key: str, value: Any) -> None:
        """Append value to a list in state."""
        if key not in self._state:
            self._state[key] = []
        if not isinstance(self._state[key], list):
            raise ValueError(f"Cannot append to non-list value at key '{key}'")
        self._state[key].append(value)

    def get_all(self) -> dict[str, Any]:
        """Get all state as a dictionary."""
        return self._state.copy()

    def persist(self) -> None:
        """Persist state to disk."""
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._persist_path, "w") as f:
            json.dump(self._state, f, indent=2, default=str)

    def load(self) -> None:
        """Load state from disk."""
        if self._persist_path.exists():
            with open(self._persist_path) as f:
                self._state = json.load(f)

    def clear(self) -> None:
        """Clear all state."""
        self._state.clear()


class AgentState:
    """State wrapper for agent context."""

    def __init__(self, state_manager: StateManager):
        self._state = state_manager

    def get(self, key: str, default: Any = None) -> Any:
        return self._state.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._state.set(key, value)
