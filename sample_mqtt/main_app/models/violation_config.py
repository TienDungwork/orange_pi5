from dataclasses import dataclass
from typing import Any

import yaml


@dataclass(frozen=True)
class ViolationRuleConfig:
    enabled: bool
    camera_id: tuple[str, ...]


@dataclass(frozen=True)
class ViolationConfig:
    rules: dict[str, ViolationRuleConfig]

    @classmethod
    def load(cls, path: str = "resources/violation/violation.yaml") -> "ViolationConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a YAML mapping")

        raw_rules = data.get("rules") or {}
        if not isinstance(raw_rules, dict):
            raise TypeError(f"Key 'rules' in {path} must be a mapping")

        rules: dict[str, ViolationRuleConfig] = {}
        for code, raw_rule in raw_rules.items():
            if not isinstance(raw_rule, dict):
                continue
            rules[str(code)] = ViolationRuleConfig(
                enabled=bool(raw_rule.get("enabled", False)),
                camera_id=_as_str_tuple(raw_rule.get("camera_id")),
            )
        return cls(rules=rules)

    def is_enabled(self, code: str, *camera_keys: Any) -> bool:
        rule = self.rules.get(str(code))
        if rule is None or not rule.enabled:
            return False
        if not rule.camera_id:
            return True
        keys = {str(key).strip() for key in camera_keys if key is not None and str(key).strip()}
        return any(camera_id in keys for camera_id in rule.camera_id)


def _as_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = (value,)
    return tuple(str(item).strip() for item in values if item is not None and str(item).strip())


violationConfig = ViolationConfig.load()
