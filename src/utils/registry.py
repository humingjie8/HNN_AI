from typing import Any, Callable, Dict, List


class Registry:
    """Simple name -> class/factory registry to decouple algorithms and benchmarks."""

    def __init__(self, name: str):
        self.name = name
        self._items: Dict[str, Any] = {}

    def register(self, *names: str) -> Callable:
        def decorator(obj: Any) -> Any:
            keys = names if names else (obj.__name__.lower(),)
            for key in keys:
                k = key.lower()
                if k in self._items:
                    raise KeyError(f"'{k}' is already registered in {self.name} registry.")
                self._items[k] = obj
            return obj

        return decorator

    def get(self, name: str) -> Any:
        key = name.lower()
        if key not in self._items:
            available = ", ".join(sorted(self._items.keys()))
            raise KeyError(f"Unknown {self.name} '{name}'. Available: [{available}]")
        return self._items[key]

    def list(self) -> List[str]:
        return sorted(self._items.keys())

    def __contains__(self, name: str) -> bool:
        return name.lower() in self._items


ALGO_REGISTRY = Registry("algorithm")
BENCHMARK_REGISTRY = Registry("benchmark")
MODEL_REGISTRY = Registry("model")
