import ast
import copy
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import yaml as _pyyaml
except ImportError:  # pragma: no cover
    _pyyaml = None


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    result = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _strip_inline_comment(text: str) -> str:
    in_single = False
    in_double = False
    for i, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or text[i - 1].isspace():
                return text[:i].rstrip()
    return text.rstrip()


def _parse_scalar_fallback(raw: str) -> Any:
    s = raw.strip()
    if s == "" or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar_fallback(part) for part in inner.split(",")]
    if s.startswith("{") and s.endswith("}"):
        try:
            return ast.literal_eval(s)
        except Exception:
            return {}
    try:
        if s.lower().startswith(("0x", "0o", "0b")):
            return int(s, 0)
        if "." not in s and "e" not in s.lower():
            return int(s)
        return float(s)
    except ValueError:
        return s


def _parse_yaml_fallback(text: str) -> Any:
    """Zero-dependency subset YAML parser supporting dicts, lists, scalars, and comments."""
    lines: List[Tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_inline_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.lstrip(" ")))

    def parse_block(idx: int, min_indent: int) -> Tuple[Any, int]:
        if idx >= len(lines):
            return {}, idx
        first_indent, first_content = lines[idx]
        if first_content.startswith("- ") or first_content == "-":
            items: List[Any] = []
            while idx < len(lines):
                ind, content = lines[idx]
                if ind < min_indent or not (content.startswith("- ") or content == "-"):
                    break
                rest = content[1:].strip()
                idx += 1
                if not rest:
                    val, idx = parse_block(idx, ind + 1)
                    items.append(val)
                elif ":" in rest and not rest.startswith(('"', "'", "[", "{")):
                    k, v_str = rest.split(":", 1)
                    obj: Dict[str, Any] = {}
                    v_str = v_str.strip()
                    if v_str == "":
                        val, idx = parse_block(idx, ind + 2)
                        obj[k.strip()] = val
                    else:
                        obj[k.strip()] = _parse_scalar_fallback(v_str)
                    if idx < len(lines) and lines[idx][0] > ind:
                        extra, idx = parse_block(idx, ind + 1)
                        if isinstance(extra, dict):
                            obj.update(extra)
                    items.append(obj)
                else:
                    items.append(_parse_scalar_fallback(rest))
            return items, idx

        mapping: Dict[str, Any] = {}
        while idx < len(lines):
            ind, content = lines[idx]
            if ind < min_indent:
                break
            if content.startswith("- "):
                break
            if ":" not in content:
                idx += 1
                continue
            k, v_str = content.split(":", 1)
            key = k.strip()
            v_str = v_str.strip()
            idx += 1
            if v_str == "":
                if idx < len(lines) and lines[idx][0] > ind:
                    val, idx = parse_block(idx, ind + 1)
                    mapping[key] = val
                else:
                    mapping[key] = None
            else:
                mapping[key] = _parse_scalar_fallback(v_str)
        return mapping, idx

    parsed, _ = parse_block(0, 0)
    return parsed


def _dump_yaml_fallback(obj: Any, indent: int = 0) -> str:
    prefix = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        out = []
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                out.append(f"{prefix}{k}:")
                out.append(_dump_yaml_fallback(v, indent + 2))
            else:
                out.append(f"{prefix}{k}: {_format_scalar_fallback(v)}")
        return "\n".join(out)
    if isinstance(obj, list):
        if not obj:
            return "[]"
        out = []
        for item in obj:
            if isinstance(item, dict) and item:
                first = True
                for k, v in item.items():
                    lead = f"{prefix}- " if first else f"{prefix}  "
                    first = False
                    if isinstance(v, (dict, list)) and v:
                        out.append(f"{lead}{k}:")
                        out.append(_dump_yaml_fallback(v, indent + 4))
                    else:
                        out.append(f"{lead}{k}: {_format_scalar_fallback(v)}")
            else:
                out.append(f"{prefix}- {_format_scalar_fallback(item)}")
        return "\n".join(out)
    return f"{prefix}{_format_scalar_fallback(obj)}"


def _format_scalar_fallback(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        return "[" + ", ".join(_format_scalar_fallback(x) for x in val) + "]"
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False)
    s = str(val)
    if s == "" or any(ch in s for ch in (":", "#", "\n")) or s in ("true", "false", "null"):
        return json.dumps(s, ensure_ascii=False)
    return s


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if _pyyaml is not None:
        data = _pyyaml.safe_load(text)
    else:
        data = _parse_yaml_fallback(text)
    return data if isinstance(data, dict) else {}


def save_yaml(data: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if _pyyaml is not None:
            _pyyaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
        else:
            f.write(_dump_yaml_fallback(data) + "\n")


def _parse_scalar(raw: str) -> Any:
    if _pyyaml is not None:
        return _pyyaml.safe_load(raw)
    return _parse_scalar_fallback(raw)


def apply_dot_overrides(cfg: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Apply CLI overrides of the form `a.b.c=value` onto a nested config dict."""
    if not overrides:
        return cfg
    merged = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format: key.subkey=value")
        key_path, raw_val = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Empty key in override '{item}'")
        cursor = merged
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = _parse_scalar(raw_val.strip())
    return merged


def compose_experiment_config(
    benchmark_cfg_path: str,
    algorithm_cfg_path: Optional[str] = None,
    overrides: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Combine benchmark YAML, algorithm YAML, and dot-notation CLI overrides."""
    cfg = load_yaml(benchmark_cfg_path)
    if algorithm_cfg_path:
        algo_cfg = load_yaml(algorithm_cfg_path)
        if "algorithm" in algo_cfg and isinstance(algo_cfg["algorithm"], dict):
            cfg = deep_merge(cfg, algo_cfg)
        else:
            cfg = deep_merge(cfg, {"algorithm": algo_cfg})
    cfg = apply_dot_overrides(cfg, overrides)
    return cfg
