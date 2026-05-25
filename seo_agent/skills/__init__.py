import json
import os
import re
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
except ImportError:  # pragma: no cover
    SentenceTransformer = None
    np = None

ToolFunc = Callable[[str], str]


class Skill:
    def __init__(
        self,
        name: str,
        description: str,
        keywords: Optional[List[str]] = None,
        example_phrases: Optional[List[str]] = None,
        tool_name: Optional[str] = None,
    ):
        self.name = name
        self.description = description
        self.keywords = [k.lower() for k in (keywords or [])]
        self.example_phrases = example_phrases or []
        self.tool_name = tool_name
        self.usage_count = 0
        self.created_at = datetime.now().isoformat()

    def can_handle(self, intent: str) -> float:
        raise NotImplementedError

    def execute(self, user_input: str, context: Dict[str, Any]) -> str:
        if self.tool_name:
            tool = context.get("tools", {}).get(self.tool_name)
            if tool:
                return tool(user_input)
            return f"Skill '{self.name}' could not find tool '{self.tool_name}'."
        return f"Skill '{self.name}' handled: {user_input}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "keywords": self.keywords,
            "example_phrases": self.example_phrases,
            "tool_name": self.tool_name,
            "usage_count": self.usage_count,
            "created_at": self.created_at,
            "type": self.__class__.__name__,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Skill":
        skill_type = payload.get("type", "KeywordSkill")
        if skill_type == "SemanticSkill":
            return SemanticSkill(
                name=payload["name"],
                description=payload["description"],
                keywords=payload.get("keywords", []),
                example_phrases=payload.get("example_phrases", []),
                tool_name=payload.get("tool_name"),
            )
        return KeywordSkill(
            name=payload["name"],
            description=payload["description"],
            keywords=payload.get("keywords", []),
            example_phrases=payload.get("example_phrases", []),
            tool_name=payload.get("tool_name"),
        )


class KeywordSkill(Skill):
    def can_handle(self, intent: str) -> float:
        lower = intent.lower()
        scores = []

        for phrase in self.example_phrases:
            if phrase.lower() in lower:
                scores.append(0.96)

        for keyword in self.keywords:
            if keyword in lower:
                scores.append(0.85)
            elif re.search(rf"\b{re.escape(keyword)}\b", lower):
                scores.append(0.9)

        return max(scores, default=0.0)


class SemanticSkill(KeywordSkill):
    _embedder = None

    @classmethod
    def _get_embedder(cls):
        if cls._embedder is None and SentenceTransformer is not None:
            cls._embedder = SentenceTransformer("all-MiniLM-L6-v2")
        return cls._embedder

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._example_embeddings = None

    def can_handle(self, intent: str) -> float:
        embedder = self._get_embedder()
        if embedder and self.example_phrases:
            try:
                if self._example_embeddings is None:
                    self._example_embeddings = embedder.encode(
                        self.example_phrases,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                    )
                query_emb = embedder.encode([intent], convert_to_numpy=True, normalize_embeddings=True)
                if np is not None:
                    scores = np.dot(self._example_embeddings, query_emb.T).flatten()
                    return float(scores.max())
            except Exception:
                pass
        return super().can_handle(intent)


class SkillStore:
    def __init__(self, tools: Optional[Dict[str, ToolFunc]] = None, path: Optional[str] = None):
        self.path = path or os.path.join(os.path.dirname(__file__), "skills.json")
        self.tools = tools or {}
        self.skills: List[Skill] = []
        self.interaction_log: List[Dict[str, Any]] = []
        self.pattern_counts: Dict[str, int] = defaultdict(int)
        self._load()
        self._register_skills_as_tools()

    def _load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except json.JSONDecodeError:
                payload = {}
        else:
            payload = {}

        saved_skills = payload.get("skills", [])
        self.interaction_log = payload.get("interaction_log", [])
        self.pattern_counts = defaultdict(int, payload.get("pattern_counts", {}))

        self.skills = [Skill.from_dict(item) for item in saved_skills]
        if not self.skills:
            self._bootstrap_default_skills()
            self._save()

    def _save(self) -> None:
        payload = {
            "skills": [skill.to_dict() for skill in self.skills],
            "interaction_log": self.interaction_log,
            "pattern_counts": dict(self.pattern_counts),
        }
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _register_skills_as_tools(self) -> None:
        for skill in self.skills:
            if skill.name not in self.tools:
                self.tools[skill.name] = self._build_skill_runner(skill)

    def _build_skill_runner(self, skill: Skill) -> ToolFunc:
        def run_tool(input_text: str) -> str:
            result = skill.execute(input_text, {"tools": self.tools, "skill_store": self})
            skill.usage_count += 1
            self._save()
            return result

        return run_tool

    def add_skill(self, skill: Skill) -> None:
        if any(existing.name == skill.name for existing in self.skills):
            return
        self.skills.append(skill)
        self.tools[skill.name] = self._build_skill_runner(skill)
        self._save()

    def log_interaction(self, user_input: str, skill_used: str, feedback: float = 1.0) -> None:
        entry = {
            "input": user_input,
            "skill": skill_used,
            "feedback": feedback,
            "timestamp": datetime.now().isoformat(),
        }
        self.interaction_log.append(entry)
        for word in set(re.findall(r"\b[a-z]{5,}\b", user_input.lower())):
            self.pattern_counts[word] += 1
        self._save()
        self.maybe_synthesize_new_skills()

    def record_input(self, user_input: str) -> None:
        self.log_interaction(user_input, "router_observation", feedback=0.0)

    def get_emerging_topics(self, threshold: int = 5) -> List[str]:
        return [
            topic for topic, count in self.pattern_counts.items()
            if count >= threshold and not self._topic_already_covered(topic)
        ]

    def get_examples_for_topic(self, topic: str, limit: int = 5) -> List[str]:
        return [
            entry["input"]
            for entry in self.interaction_log
            if topic in entry["input"].lower()
        ][:limit]

    def maybe_synthesize_new_skills(self, threshold: int = 5) -> List[Skill]:
        new_skills: List[Skill] = []
        for topic in self.get_emerging_topics(threshold=threshold):
            example_inputs = self.get_examples_for_topic(topic)
            skill = self.synthesize_skill_from_pattern(topic, example_inputs)
            if skill:
                self.add_skill(skill)
                new_skills.append(skill)
        return new_skills

    def synthesize_skill_from_pattern(self, topic: str, example_inputs: List[str]) -> Optional[Skill]:
        if not example_inputs:
            return None
        name = f"{topic.replace(' ', '_')}_skill"
        description = (
            f"Handles recurring requests about '{topic}' using keyword and example phrase matching."
        )
        tool_name = self._guess_tool_for_topic(topic)
        return KeywordSkill(
            name=name,
            description=description,
            keywords=[topic],
            example_phrases=example_inputs,
            tool_name=tool_name,
        )

    def _guess_tool_for_topic(self, topic: str) -> str:
        lower = topic.lower()
        if any(term in lower for term in ["note", "vault", "obsidian", "email", "finance", "expense"]):
            return "obsidian_search"
        if any(term in lower for term in ["web", "search", "news", "current", "latest"]):
            return "web_search"
        if any(term in lower for term in ["seo", "keyword", "rank", "backlink", "meta"]):
            return "seo"
        if any(term in lower for term in ["code", "python", "bug", "script", "function", "program"]):
            return "code"
        if any(term in lower for term in ["analysis", "analyze", "insight", "pattern", "data"]):
            return "analysis"
        return "general"

    def _topic_already_covered(self, topic: str) -> bool:
        lower = topic.lower()
        return any(
            lower in skill.name.lower()
            or any(lower in keyword for keyword in skill.keywords)
            for skill in self.skills
        )

    def _bootstrap_default_skills(self) -> None:
        defaults = [
            KeywordSkill(
                name="seo_skill",
                description="Handles SEO content requests.",
                keywords=["seo", "keyword", "search engine", "rank", "backlink", "meta description"],
                example_phrases=["write SEO content", "optimize for search", "keyword strategy"],
                tool_name="seo",
            ),
            KeywordSkill(
                name="code_skill",
                description="Handles code questions and generation requests.",
                keywords=["code", "python", "script", "bug", "function", "program"],
                example_phrases=["write a Python function", "debug this code", "implement"],
                tool_name="code",
            ),
            KeywordSkill(
                name="research_skill",
                description="Handles research and knowledge analysis requests.",
                keywords=["research", "study", "analysis", "statistics", "data"],
                example_phrases=["research", "what does the data say", "investigate"],
                tool_name="research",
            ),
            KeywordSkill(
                name="writing_skill",
                description="Handles general writing and content creation requests.",
                keywords=["write", "draft", "blog", "article", "story", "copy"],
                example_phrases=["write a blog post", "draft an email", "compose"],
                tool_name="writing",
            ),
            KeywordSkill(
                name="analysis_skill",
                description="Handles requests for analysis, summarization, and insight.",
                keywords=["analyze", "analysis", "summary", "insight", "pattern"],
                example_phrases=["analyze this", "summarize", "what are the key points"],
                tool_name="analysis",
            ),
            KeywordSkill(
                name="web_search_skill",
                description="Handles requests for recent or online information.",
                keywords=["search", "web", "latest", "news", "current"],
                example_phrases=["find the latest", "search online", "what's new"],
                tool_name="web_search",
            ),
            KeywordSkill(
                name="obsidian_skill",
                description="Handles note-taking and Obsidian vault requests.",
                keywords=["note", "obsidian", "vault", "expense", "email", "log"],
                example_phrases=["save this note", "read my note", "log an expense"],
                tool_name="obsidian_search",
            ),
            KeywordSkill(
                name="vector_insert_skill",
                description="Handles explicit memory save requests.",
                keywords=["remember", "remember that", "save to memory", "store"],
                example_phrases=["remember that", "save this", "store this information"],
                tool_name="vector_insert",
            ),
            KeywordSkill(
                name="vector_search_skill",
                description="Handles memory recall queries.",
                keywords=["remember", "what do you know", "recall", "memory"],
                example_phrases=["what do you remember", "recall from memory"],
                tool_name="vector_search",
            ),
        ]
        for skill in defaults:
            self.add_skill(skill)


class SkillRouter:
    def __init__(self, store: SkillStore):
        self.store = store

    def route(self, user_input: str, context: Dict[str, Any]) -> Optional[Skill]:
        best_skill: Optional[Skill] = None
        best_score = 0.0
        for skill in self.store.skills:
            score = skill.can_handle(user_input)
            score *= (1 + 0.1 * skill.usage_count)
            if score > best_score:
                best_score = score
                best_skill = skill

        return best_skill if best_score > 0.3 else None
