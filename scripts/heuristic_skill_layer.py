import argparse
import json
import os
from dataclasses import dataclass


@dataclass
class AppliedSkill:
    name: str
    priority: int
    instruction: str
    few_shots: list


class HeuristicSkillLayer:
    def __init__(self, config_path, max_skills=2, max_few_shots=2):
        self.config_path = os.path.abspath(config_path)
        self.max_skills = max_skills
        self.max_few_shots = max_few_shots
        self.skills = self._load()

    def _load(self):
        with open(self.config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [s for s in data.get("skills", []) if s.get("enabled", True)]

    @staticmethod
    def _modalities(has_audio=False, has_image=False):
        values = {"text"}
        if has_audio:
            values.add("audio")
        if has_image:
            values.add("image")
        return values

    @staticmethod
    def _keyword_score(prompt, triggers):
        prompt_l = (prompt or "").lower()
        return sum(1 for trigger in triggers or [] if str(trigger).lower() in prompt_l)

    def match(self, prompt, has_audio=False, has_image=False):
        modalities = self._modalities(has_audio=has_audio, has_image=has_image)
        matched = []
        for skill in self.skills:
            skill_modalities = set(skill.get("modalities") or ["text"])
            if not skill_modalities.intersection(modalities):
                continue
            keyword_score = self._keyword_score(prompt, skill.get("triggers", []))
            modality_bonus = 1 if (("audio" in modalities and "audio" in skill_modalities) or ("image" in modalities and "image" in skill_modalities)) else 0
            if keyword_score == 0 and modality_bonus == 0:
                continue
            priority = int(skill.get("priority", 0)) + keyword_score * 10 + modality_bonus * 20
            matched.append(AppliedSkill(
                name=skill.get("name", "unnamed_skill"),
                priority=priority,
                instruction=skill.get("instruction", "").strip(),
                few_shots=skill.get("few_shots", [])[: self.max_few_shots],
            ))
        return sorted(matched, key=lambda s: s.priority, reverse=True)[: self.max_skills]

    def augment_prompt(self, prompt, has_audio=False, has_image=False):
        applied = self.match(prompt, has_audio=has_audio, has_image=has_image)
        if not applied:
            return prompt, []
        blocks = ["以下是推論時套用的 heuristic skill，不代表模型權重已被更新。請依照 skill 限制回答。"]
        for skill in applied:
            blocks.append(f"[{skill.name}]\n{skill.instruction}")
            for shot in skill.few_shots:
                user = str(shot.get("user", "")).strip()
                assistant = str(shot.get("assistant", "")).strip()
                if user and assistant:
                    blocks.append(f"範例輸入：{user}\n範例輸出：{assistant}")
        return "\n\n".join(blocks) + "\n\n" + (prompt or ""), [s.name for s in applied]


def main():
    parser = argparse.ArgumentParser(description="Preview MiniMind-O heuristic skill prompt augmentation")
    parser.add_argument("--config", default="../heuristic_skills/skills.json")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--audio", action="store_true")
    parser.add_argument("--image", action="store_true")
    args = parser.parse_args()

    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.abspath(config_path if os.path.exists(config_path) else os.path.join(os.path.dirname(__file__), config_path))
    layer = HeuristicSkillLayer(config_path)
    augmented, applied = layer.augment_prompt(args.prompt, has_audio=args.audio, has_image=args.image)
    print("Applied:", ", ".join(applied) if applied else "none")
    print("---")
    print(augmented)


if __name__ == "__main__":
    main()
