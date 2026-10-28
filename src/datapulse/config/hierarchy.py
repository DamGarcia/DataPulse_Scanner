from typing import List, Dict

ENV_HIERARCHY: List[str] = ["DEV", "TEST", "UAT", "PROD"]

class PromotionHierarchyEngine:
    @staticmethod
    def derive_baseline_environments(target_env: str) -> List[str]:
        target_upper = target_env.strip().upper()
        if target_upper not in ENV_HIERARCHY:
            raise ValueError(f"Unknown environment: {target_upper}")
        
        target_idx = ENV_HIERARCHY.index(target_upper)
        return ENV_HIERARCHY[target_idx:]

    @staticmethod
    def get_comparison_rule_summary(target_env: str, baseline_envs: List[str]) -> str:
        return f"{target_env} target -> compare with {' + '.join(baseline_envs)}"
