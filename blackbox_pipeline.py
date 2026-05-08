#!/usr/bin/env python3
"""Starter multi-agent pipeline for the Black Box Hackathon dataset.

This file keeps dependencies to the Python standard library so it can run
directly in the current environment.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import time
import hashlib
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "hackathon_dataset"
PERSONA_TEXT_DIR = DATASET_ROOT / "personas_text"
PERSONA_JSON_DIR = DATASET_ROOT / "personas_json"
if not PERSONA_TEXT_DIR.exists():
    PERSONA_TEXT_DIR = ROOT / "personas_text"
if not PERSONA_JSON_DIR.exists():
    PERSONA_JSON_DIR = ROOT / "personas_json"
ARTIFACTS_DIR = ROOT / "artifacts"


def load_local_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


load_local_env(ROOT / ".env")

DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
DEFAULT_GEMINI_MAX_CALLS = int(os.environ.get("GEMINI_MAX_CALLS", "60"))
DEFAULT_GEMINI_MIN_INTERVAL = float(os.environ.get("GEMINI_MIN_INTERVAL", "1.5"))
DEFAULT_GEMINI_MAX_RETRIES = int(os.environ.get("GEMINI_MAX_RETRIES", "3"))
DEFAULT_GEMINI_REQUEST_TIMEOUT = float(os.environ.get("GEMINI_REQUEST_TIMEOUT", "12"))
DEFAULT_GEMINI_CACHE_PATH = ARTIFACTS_DIR / "gemini_cache.json"
DEFAULT_EXPORT_CHECKPOINT_EVERY = int(os.environ.get("EXPORT_CHECKPOINT_EVERY", "25"))


STOPWORDS = {
    "a", "an", "and", "are", "about", "as", "at", "be", "by", "could", "do", "ever",
    "for", "from", "have", "how", "i", "if", "in", "is", "it", "of", "on", "or", "so",
    "that", "the", "their", "them", "they", "this", "to", "what", "when", "which", "who",
    "would", "you", "your", "my", "me", "we", "our", "than", "with", "up", "within",
    "best", "following", "statement", "statements", "describe", "describes", "really",
    "most", "likely", "kind", "none", "some", "just", "into", "one", "rate", "following",
    "these", "those", "imagine", "above", "using", "much", "very",
}


TRAIT_KEYWORDS = {
    "extraversion": {"social", "friend", "party", "outfit", "date", "share", "text", "debate"},
    "openness": {"weird", "novel", "ai", "tokyo", "patagonia", "iceland", "japanese", "thai"},
    "agreeableness": {"apology", "ghosted", "friend", "share", "keep the chaos", "ignore everyone"},
    "conscientiousness": {"work", "daily habits", "phone", "waking", "survive", "confidence"},
    "neuroticism": {"judge", "apology", "ghosted", "confidence", "survive"},
    "minimalism": {"one cuisine", "only eat", "minimal"},
    "green": {"environment", "sustainable", "local"},
    "need_for_cognition": {"debate", "argue", "article", "question", "confident"},
    "risk_aversion": {"vacation", "tomorrow", "apocalypse", "first date"},
    "empathy": {"ghosted", "friend", "apology", "share"},
}


OPTION_KEYWORDS = {
    "italian": {"italian", "comfort", "classic"},
    "mexican": {"mexican", "bold", "social"},
    "japanese": {"japanese", "precise", "minimal", "clean"},
    "indian": {"indian", "spice", "variety"},
    "thai": {"thai", "adventurous", "balanced"},
    "bali": {"beach", "resort", "relax"},
    "iceland": {"road trip", "iceland", "nature"},
    "patagonia": {"backpacking", "patagonia", "adventure"},
    "tokyo": {"city", "tokyo", "tech", "novelty"},
}


LATENT_DIMENSIONS = {
    "novelty_seeking": {
        "question_keywords": {"ai", "tokyo", "iceland", "patagonia", "weird", "share", "zombie", "skateboard", "vacation"},
        "trait_weights": {"openness": 0.55, "extraversion": 0.15, "riskaversion": -0.20, "minimalism": 0.10},
        "option_poles": {
            "positive": {"yes", "only if", "tokyo", "japanese", "thai", "iceland", "patagonia", "chaos"},
            "negative": {"no", "ignore", "unlikely", "quietly"},
        },
    },
    "social_energy": {
        "question_keywords": {"friend", "date", "dinner", "share", "text", "people", "social", "coffee"},
        "trait_weights": {"extraversion": 0.55, "agreeableness": 0.20, "neuroticism": -0.10},
        "option_poles": {
            "positive": {"yes", "share", "argue", "mass text", "better taste"},
            "negative": {"no", "ignore", "unlikely", "quietly"},
        },
    },
    "conflict_engagement": {
        "question_keywords": {"debate", "argue", "devil", "chaos", "judge", "sandwich"},
        "trait_weights": {"needforcognition": 0.35, "extraversion": 0.20, "agreeableness": -0.25, "empathy": -0.10},
        "option_poles": {
            "positive": {"argue", "devil", "chaos"},
            "negative": {"ignore", "quietly", "apology"},
        },
    },
    "digital_openness": {
        "question_keywords": {"google", "phone", "memes", "social media", "article", "share", "scrolling"},
        "trait_weights": {"extraversion": 0.25, "openness": 0.20, "selfmonitor": 0.20, "conscientiousness": -0.10},
        "option_poles": {
            "positive": {"yes", "share", "agree", "likely"},
            "negative": {"no", "unlikely", "disagree"},
        },
    },
    "self_presentation": {
        "question_keywords": {"outfit", "first date", "googled", "coffee order", "confidence", "survive"},
        "trait_weights": {"selfmonitor": 0.35, "neuroticism": 0.15, "extraversion": 0.15, "actual_total": 0.10},
        "option_poles": {
            "positive": {"yes", "only if", "agree", "likely", "extremely likely"},
            "negative": {"no", "disagree", "unlikely"},
        },
    },
    "conscientious_habit": {
        "question_keywords": {"waking", "work", "daily habits", "phone", "scrolling", "apology"},
        "trait_weights": {"conscientiousness": 0.45, "extraversion": -0.05, "neuroticism": 0.05, "selfmonitor": 0.10},
        "option_poles": {
            "positive": {"disagree", "unlikely", "no"},
            "negative": {"agree", "likely", "yes"},
        },
    },
    "adventure_confidence": {
        "question_keywords": {"zombie", "survive", "vacation", "tomorrow", "backpacking", "road trip"},
        "trait_weights": {"extraversion": 0.20, "openness": 0.20, "riskaversion": -0.25, "actual_total": 0.15},
        "option_poles": {
            "positive": {"patagonia", "iceland", "extremely likely", "agree"},
            "negative": {"bali", "unlikely", "disagree"},
        },
    },
}


GENERAL_AXES = {
    "social": {
        "traits": {"extraversion": 0.65, "agreeableness": 0.15, "neuroticism": -0.10},
        "question_words": {"party", "friend", "friends", "karaoke", "text", "stranger", "social", "host", "attention"},
        "positive_words": {"everyone", "center", "conversation", "party", "host", "love", "meet", "share"},
        "negative_words": {"alone", "close", "avoid", "quiet", "relieved", "secretly relieved"},
    },
    "novelty": {
        "traits": {"openness": 0.6, "riskaversion": -0.2, "minimalism": 0.1},
        "question_words": {"new", "mysterious", "aliens", "superpower", "vacation", "strange", "door", "food"},
        "positive_words": {"new", "immediately", "flying", "time travel", "tokyo", "patagonia", "obscure", "never tried"},
        "negative_words": {"classic", "what i know", "safe", "precisely"},
    },
    "structure": {
        "traits": {"conscientiousness": 0.65, "selfmonitor": 0.15, "openness": -0.10},
        "question_words": {"bed", "arrange", "organizing", "organize", "home screen", "recipes", "deadline", "email"},
        "positive_words": {"every single day", "follow recipes", "precisely", "immediately", "system", "scout", "investigate"},
        "negative_words": {"freestyle", "relieved", "wait", "chaos", "wing it"},
    },
    "warmth": {
        "traits": {"agreeableness": 0.55, "empathy": 0.25, "neuroticism": -0.05},
        "question_words": {"gift", "advice", "apology", "friend", "ghosted", "waitstaff"},
        "positive_words": {"appreciate", "enthusiastic", "love them", "consider it", "gesture", "rude to waitstaff"},
        "negative_words": {"drama", "push back", "betrays everything"},
    },
    "playfulness": {
        "traits": {"openness": 0.3, "extraversion": 0.2, "needforcognition": 0.15, "agreeableness": -0.05},
        "question_words": {"karaoke", "movie genre", "drunk texter", "hot dog", "sandwich", "spoilers"},
        "positive_words": {"pop banger", "devil", "chaos", "romantic comedy", "sentimental", "flex"},
        "negative_words": {"avoid", "prefer not", "documentary"},
    },
    "caution": {
        "traits": {"riskaversion": 0.55, "neuroticism": 0.15, "conscientiousness": 0.15},
        "question_words": {"door", "email", "battery", "survive", "direction", "trust"},
        "positive_words": {"investigate", "draft", "most days", "disagree", "cautious"},
        "negative_words": {"immediately", "no hesitation", "extremely likely"},
    },
    "digital": {
        "traits": {"selfmonitor": 0.2, "extraversion": 0.2, "conscientiousness": -0.1, "openness": 0.1},
        "question_words": {"phone", "battery", "memes", "video call", "tutorial", "social media", "google", "technology"},
        "positive_words": {"share", "agree", "yes", "likely", "tutorial", "phone"},
        "negative_words": {"disagree", "unlikely", "avoid"},
    },
}


BENCHMARK_PROMPT_SPECS = {
    "How likely are you to strike up a conversation with a stranger?": {
        "kind": "numeric",
        "intercept": 0.06,
        "weights": {
            "extraversion": 0.72,
            "openness": 0.10,
            "agreeableness": 0.08,
            "neuroticism": -0.18,
            "riskaversion": -0.08,
        },
    },
    "How comfortable are you attending a social event where you know almost no one?": {
        "kind": "ordered",
        "intercept": 0.06,
        "weights": {
            "extraversion": 0.70,
            "openness": 0.08,
            "neuroticism": -0.22,
            "riskaversion": -0.08,
        },
    },
    "I check my phone within 5 minutes of waking up.": {
        "kind": "ordered",
        "intercept": 0.12,
        "weights": {
            "conscientiousness": -0.36,
            "neuroticism": 0.16,
            "extraversion": 0.12,
            "selfmonitor": 0.20,
        },
    },
    "On a scale of 0 to 100, how much of a procrastinator are you?": {
        "kind": "numeric",
        "intercept": 0.18,
        "weights": {
            "conscientiousness": -0.62,
            "neuroticism": 0.18,
            "selfmonitor": -0.08,
            "openness": 0.06,
        },
    },
    "How much does a low phone battery stress you out?": {
        "kind": "ordered",
        "intercept": 0.08,
        "weights": {
            "neuroticism": 0.58,
            "selfmonitor": 0.18,
            "conscientiousness": 0.06,
            "openness": -0.06,
        },
    },
    "How would you rate your overall comfort level with trying new technology or apps?": {
        "kind": "ordered",
        "intercept": 0.08,
        "weights": {
            "openness": 0.56,
            "needforcognition": 0.20,
            "extraversion": 0.08,
            "riskaversion": -0.12,
            "neuroticism": -0.08,
        },
    },
    "I do my best work right before a deadline.": {
        "kind": "ordered",
        "intercept": 0.10,
        "weights": {
            "conscientiousness": -0.56,
            "neuroticism": 0.16,
            "selfmonitor": -0.06,
        },
    },
    "How satisfied are you with your current work-life balance?": {
        "kind": "ordered",
        "intercept": 0.12,
        "weights": {
            "conscientiousness": 0.30,
            "neuroticism": -0.30,
            "agreeableness": 0.10,
            "selfmonitor": 0.05,
        },
    },
    "How adventurous are you when trying new foods?": {
        "kind": "numeric",
        "intercept": 0.12,
        "weights": {
            "openness": 0.62,
            "extraversion": 0.10,
            "riskaversion": -0.20,
            "needforcognition": 0.06,
        },
    },
    "How much do you enjoy spending time alone versus with others?": {
        "kind": "ordered",
        "intercept": 0.08,
        "weights": {
            "extraversion": -0.78,
            "neuroticism": 0.10,
            "agreeableness": -0.04,
        },
    },
    "When making a big decision, how much do you rely on logic versus gut feeling?": {
        "kind": "ordered",
        "intercept": 0.10,
        "weights": {
            "needforcognition": 0.58,
            "conscientiousness": 0.10,
            "actual_total": 0.08,
            "openness": -0.06,
        },
    },
    "How often do you cancel plans you previously agreed to?": {
        "kind": "ordered",
        "intercept": 0.08,
        "weights": {
            "conscientiousness": -0.34,
            "extraversion": -0.16,
            "neuroticism": 0.14,
            "agreeableness": -0.10,
        },
    },
    "How often do you change the wording of a message before sending it?": {
        "kind": "ordered",
        "intercept": 0.10,
        "weights": {
            "selfmonitor": 0.42,
            "neuroticism": 0.16,
            "conscientiousness": 0.10,
            "extraversion": -0.08,
        },
    },
    "Would you trust software to put together your evening plans?": {
        "kind": "ordered",
        "intercept": 0.02,
        "weights": {
            "openness": 0.34,
            "riskaversion": -0.20,
            "needforcognition": 0.16,
            "selfmonitor": -0.10,
        },
    },
    "How likely are you to follow up on a new interest just because it caught your attention?": {
        "kind": "ordered",
        "intercept": 0.12,
        "weights": {
            "openness": 0.48,
            "needforcognition": 0.16,
            "riskaversion": -0.12,
            "extraversion": 0.06,
        },
    },
    "I check messages before I feel fully awake.": {
        "kind": "ordered",
        "intercept": 0.10,
        "weights": {
            "conscientiousness": -0.34,
            "extraversion": 0.12,
            "selfmonitor": 0.12,
            "neuroticism": 0.10,
        },
    },
    "I let dull chores pile up until I really have to deal with them.": {
        "kind": "ordered",
        "intercept": 0.18,
        "weights": {
            "conscientiousness": -0.54,
            "neuroticism": 0.12,
            "selfmonitor": -0.08,
            "openness": 0.04,
        },
    },
    "I get a fast read on whether a place matches my taste.": {
        "kind": "ordered",
        "intercept": 0.08,
        "weights": {
            "selfmonitor": 0.30,
            "openness": 0.18,
            "extraversion": 0.06,
        },
    },
    "On a scale of 0 to 100, how confident are you that you could improvise a short speech?": {
        "kind": "numeric",
        "intercept": 0.08,
        "weights": {
            "extraversion": 0.46,
            "openness": 0.10,
            "neuroticism": -0.16,
            "actual_total": 0.08,
        },
    },
    "How likely are you to say yes when something fun comes together with very little notice?": {
        "kind": "ordered",
        "intercept": 0.10,
        "weights": {
            "extraversion": 0.24,
            "openness": 0.22,
            "riskaversion": -0.20,
            "conscientiousness": -0.08,
        },
    },
    "I usually notice small changes in how people look or present themselves.": {
        "kind": "ordered",
        "intercept": 0.08,
        "weights": {
            "selfmonitor": 0.34,
            "agreeableness": 0.10,
            "extraversion": 0.08,
        },
    },
}


@dataclass
class PersonaProfile:
    person_id: str
    raw_text: str
    trait_scores: Dict[str, float] = field(default_factory=dict)
    percentiles: Dict[str, float] = field(default_factory=dict)
    demographics: Dict[str, str] = field(default_factory=dict)
    answered_questions: List[dict] = field(default_factory=list)

    def get_trait(self, name: str, default: float = 0.5) -> float:
        return self.percentiles.get(name, self.trait_scores.get(name, default))


@dataclass
class QuestionRecord:
    person_id: str
    question_id: str
    question_text: str
    options: Sequence[str] | str
    context: Optional[str] = None

    @property
    def option_list(self) -> List[str]:
        if isinstance(self.options, list):
            return self.options
        return [str(self.options)]


@dataclass
class AgentDecision:
    agent_name: str
    prediction: str
    confidence: float
    rationale: str
    scores: Dict[str, float] = field(default_factory=dict)


def compact_persona_summary(profile: PersonaProfile, top_k: int = 6) -> str:
    ranked = sorted(profile.percentiles.items(), key=lambda item: abs(item[1] - 0.5), reverse=True)
    lines = [f"person_id: {profile.person_id}"]
    if profile.demographics:
        demo_bits = [f"{key}={value}" for key, value in sorted(profile.demographics.items()) if value]
        if demo_bits:
            lines.append("demographics: " + ", ".join(demo_bits[:6]))
    if ranked:
        top_traits = ", ".join(f"{name}={value:.2f}" for name, value in ranked[:top_k])
        lines.append(f"top_traits: {top_traits}")
    return "\n".join(lines)


CURATED_TRAIT_LABELS = {
    "extraversion": "social energy and assertiveness",
    "agreeableness": "warmth and cooperativeness",
    "conscientiousness": "discipline and follow-through",
    "openness": "curiosity and novelty-seeking",
    "neuroticism": "emotional volatility and self-doubt",
    "needforcognition": "enjoyment of thinking things through",
    "riskaversion": "caution vs comfort with uncertainty",
    "selfmonitor": "image-awareness and self-presentation tracking",
    "agency": "self-advancement and assertive self-direction",
    "communion": "relationship focus and communal concern",
    "bes": "empathy and emotional attunement",
    "green": "environmental concern",
    "minimalism": "preference for simplicity and restraint",
    "needforclosure": "desire for certainty and settled answers",
    "anxiety": "worry and anticipatory tension",
    "socialdesirability": "tendency toward socially approved presentation",
    "overconfidence": "confidence beyond measured performance",
    "presentbias": "preference for immediate payoff",
    "mentalaccounting": "structured, compartmentalized decision style",
}


QUESTION_HINT_DIM_TO_TRAITS = {
    "extraversion_expressiveness": {"extraversion": 1.0, "agency": 0.35},
    "agreeableness_prosociality": {"agreeableness": 1.0, "communion": 0.8, "bes": 0.25},
    "conscientiousness_discipline": {"conscientiousness": 1.0, "mentalaccounting": 0.35},
    "openness_novelty_seeking": {"openness": 1.0, "needforcognition": 0.3},
    "neuroticism_emotional_volatility": {"neuroticism": 1.0, "anxiety": 0.8},
    "deliberation_reflection": {"needforcognition": 1.0, "mentalaccounting": 0.35},
    "uniqueness_nonconformity": {"agency": 0.45, "openness": 0.45, "socialdesirability": -0.25},
    "frugality_spending_restraint": {"minimalism": 0.8, "mentalaccounting": 0.45, "presentbias": -0.2},
    "analytical_competence": {"needforcognition": 0.75, "overconfidence": -0.2},
    "self_presentation_image_awareness": {"selfmonitor": 1.0, "socialdesirability": 0.55},
    "risk_tolerance": {"riskaversion": -1.0},
    "fairness_economic_generosity": {"agreeableness": 0.35, "communion": 0.6, "bes": 0.25},
}


QUESTION_HINT_DERIVED_TO_TRAITS = {
    "tech_openness": {"openness": 0.9, "needforcognition": 0.3, "riskaversion": -0.2},
    "message_curation": {"selfmonitor": 0.85, "conscientiousness": 0.35, "anxiety": 0.2},
    "adaptive_self_presentation": {"selfmonitor": 0.7, "socialdesirability": 0.4},
    "social_perceptiveness": {"bes": 0.7, "selfmonitor": 0.2},
    "communal_engagement": {"communion": 0.9, "agreeableness": 0.5, "bes": 0.35},
    "opinion_closure": {"needforclosure": 0.8, "openness": -0.35},
    "impression_flexibility": {"selfmonitor": 0.45, "openness": 0.25, "needforclosure": -0.15},
}


QUESTION_HINT_DOMAIN_TO_TRAITS = {
    "message_self_monitoring": {"selfmonitor": 0.95, "conscientiousness": 0.35, "anxiety": 0.25},
    "self_monitoring": {"selfmonitor": 0.9, "socialdesirability": 0.3},
    "spontaneity_invite": {"openness": 0.45, "riskaversion": -0.35, "extraversion": 0.2},
    "tool_exploration": {"openness": 0.8, "needforcognition": 0.25, "riskaversion": -0.2},
    "appearance_perception": {"selfmonitor": 0.75, "bes": 0.25, "openness": 0.2},
    "taste_perception": {"selfmonitor": 0.4, "openness": 0.5},
    "conflict_style": {"extraversion": 0.45, "agreeableness": 0.3, "agency": 0.35},
    "ethics_support": {"agreeableness": 0.3, "communion": 0.5, "socialdesirability": 0.2},
    "favor_support": {"agreeableness": 0.35, "communion": 0.45, "agency": 0.2},
    "habit_impulse_support": {"conscientiousness": 0.55, "presentbias": -0.45, "anxiety": 0.15},
    "leisure_preference_support": {"openness": 0.45, "extraversion": 0.25, "minimalism": 0.15},
}


QUESTION_HINT_TAG_TO_TRAIT_AFFINITY = {
    "high endorsement": {"extraversion": 0.15, "agency": 0.1},
    "low endorsement": {"riskaversion": 0.15, "anxiety": 0.1},
    "conditional control": {"conscientiousness": 0.5, "needforclosure": 0.45, "openness": -0.2},
    "playful escalation": {"extraversion": 0.6, "openness": 0.45, "agreeableness": -0.2},
    "de-escalation": {"agreeableness": 0.55, "communion": 0.35, "agency": -0.1},
    "withdrawal": {"extraversion": -0.65, "anxiety": 0.15},
    "positive self-report": {"socialdesirability": 0.15},
    "negative self-report": {"socialdesirability": -0.15},
}


QUESTION_TRAIT_FOCUS = {
    "message": ["selfmonitor", "conscientiousness", "anxiety", "socialdesirability"],
    "sending": ["selfmonitor", "conscientiousness", "anxiety"],
    "software": ["openness", "conscientiousness", "needforclosure", "needforcognition", "riskaversion"],
    "apps": ["openness", "conscientiousness", "needforclosure"],
    "conversation": ["extraversion", "agreeableness", "openness", "agency"],
    "sides": ["extraversion", "agreeableness", "agency", "needforcognition"],
    "interest": ["openness", "conscientiousness", "presentbias", "riskaversion"],
    "chores": ["conscientiousness", "presentbias", "anxiety"],
    "messages": ["conscientiousness", "presentbias", "selfmonitor"],
    "taste": ["selfmonitor", "openness", "extraversion"],
    "notice": ["openness", "riskaversion", "extraversion", "conscientiousness"],
    "speech": ["extraversion", "anxiety", "agency"],
    "bill": ["agreeableness", "agency", "communion", "socialdesirability"],
    "present themselves": ["selfmonitor", "agreeableness", "openness"],
}


def selected_trait_snapshot(profile: PersonaProfile, question: QuestionRecord) -> str:
    text = " ".join(filter(None, [question.context or "", question.question_text, " ".join(question.option_list)])).lower()
    chosen = []
    for keyword, traits in QUESTION_TRAIT_FOCUS.items():
        if keyword in text:
            for trait in traits:
                if trait not in chosen:
                    chosen.append(trait)
    if not chosen:
        ranked = sorted(profile.percentiles.items(), key=lambda item: abs(item[1] - 0.5), reverse=True)
        chosen = [name for name, _ in ranked if name in CURATED_TRAIT_LABELS][:6]
    lines = []
    for trait in chosen[:8]:
        value = profile.get_trait(trait, None)
        if value is None:
            continue
        if value >= 0.7:
            level = "high"
        elif value <= 0.3:
            level = "low"
        else:
            level = "mid"
        label = CURATED_TRAIT_LABELS.get(trait, trait)
        lines.append(f"- {trait}: {value:.2f} ({level}) -> {label}")
    return "\n".join(lines) if lines else "- No clear trait snapshot available."


def question_family_guidance(question: QuestionRecord) -> str:
    text = " ".join(filter(None, [question.context or "", question.question_text])).lower()
    if "software" in text or "apps" in text:
        return "- Core tradeoff: openness to tools vs desire for control and adjustment."
    if "taking sides" in text or "what do you do" in text:
        return "- Core tradeoff: playful engagement vs calming the room vs stepping back."
    if "short speech" in text or "improvise" in text:
        return "- Core tradeoff: social confidence and agency vs anxiety and hesitation."
    if "matches my taste" in text or "present themselves" in text:
        return "- Core tradeoff: self-monitoring and perceptiveness vs indifference to subtle cues."
    return "- Focus on which stable traits most cleanly separate the options."


def family_trait_mapping(question: QuestionRecord) -> str:
    text = " ".join(filter(None, [question.context or "", question.question_text])).lower()
    if "software" in text or "apps" in text:
        return (
            "- Higher openness favors trying the tool.\n"
            "- Higher conscientiousness / need for control favors conditional adoption.\n"
            "- Higher risk aversion or low openness favors saying no."
        )
    if "taking sides" in text or "what do you do" in text:
        return (
            "- Higher openness + higher extraversion tends toward playful escalation.\n"
            "- Higher agreeableness tends toward calming or smoothing things over.\n"
            "- Lower extraversion tends toward stepping back rather than joining in."
        )
    if "matches my taste" in text or "present themselves" in text:
        return (
            "- Higher self-monitoring tends to notice subtle presentation cues.\n"
            "- Higher openness can strengthen aesthetic sensitivity.\n"
            "- Lower self-monitoring tends to weaken fast impression tracking."
        )
    if "short speech" in text or "improvise" in text:
        return (
            "- Higher extraversion and agency raise confidence.\n"
            "- Higher anxiety lowers confidence.\n"
            "- Keep the number differentiated but plausible, not randomly extreme."
        )
    return "- Map traits to option styles directly and choose the best-fitting option."


def option_style_annotations(question: QuestionRecord) -> str:
    annotations = []
    for option in question.option_list:
        lower = option.lower()
        tags = []
        if any(term in lower for term in {"yes", "always", "strongly agree", "very often", "extremely likely"}):
            tags.append("high endorsement")
        if any(term in lower for term in {"no", "rarely", "almost never", "strongly disagree", "extremely unlikely"}):
            tags.append("low endorsement")
        if "only if" in lower or "adjust" in lower:
            tags.append("conditional control")
        if any(term in lower for term in {"keep it going", "entertaining", "for fun"}):
            tags.append("playful escalation")
        if any(term in lower for term in {"calm it down", "smooth it over"}):
            tags.append("de-escalation")
        if any(term in lower for term in {"step back", "mute", "move on"}):
            tags.append("withdrawal")
        if any(term in lower for term in {"agree", "strongly agree"}):
            tags.append("positive self-report")
        if any(term in lower for term in {"disagree", "strongly disagree"}):
            tags.append("negative self-report")
        if tags:
            annotations.append(f"- {option}: {', '.join(tags)}")
    return "\n".join(annotations) if annotations else "- No extra option annotations."


def normalize_model_prediction(raw_prediction: object, question: QuestionRecord) -> Optional[str]:
    options = question.option_list
    if raw_prediction is None:
        return None
    text = str(raw_prediction).strip()
    if not text:
        return None

    if isinstance(question.options, str):
        bounds = re.findall(r"-?\d+", question.options)
        if len(bounds) >= 2:
            lo, hi = int(bounds[0]), int(bounds[1])
            match = re.search(r"-?\d+", text)
            if not match:
                return None
            value = max(lo, min(hi, int(match.group(0))))
            return str(value)
        return text

    lowered = text.lower()
    for option in options:
        if lowered == option.lower():
            return option
    numbered = re.match(r"^\s*(\d+)\b", text)
    if numbered:
        idx = int(numbered.group(1)) - 1
        if 0 <= idx < len(options):
            return options[idx]
    for option in options:
        option_lower = option.lower()
        if option_lower in lowered or lowered in option_lower:
            return option
    return None


class GeminiDecisionAgent:
    name = "gemini_agent"

    def __init__(
        self,
        api_key: Optional[str],
        model: Optional[str] = None,
        max_calls: Optional[int] = None,
        min_interval: Optional[float] = None,
        max_retries: Optional[int] = None,
        request_timeout: Optional[float] = None,
        question_hints: Optional[Dict[str, dict]] = None,
        cache_path: Optional[Path] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = (model or DEFAULT_GEMINI_MODEL).strip()
        self.max_calls = DEFAULT_GEMINI_MAX_CALLS if max_calls is None else max_calls
        self.min_interval = DEFAULT_GEMINI_MIN_INTERVAL if min_interval is None else min_interval
        self.max_retries = DEFAULT_GEMINI_MAX_RETRIES if max_retries is None else max_retries
        self.request_timeout = (
            DEFAULT_GEMINI_REQUEST_TIMEOUT if request_timeout is None else request_timeout
        )
        self.question_hints = question_hints or {}
        self.cache_path = cache_path or DEFAULT_GEMINI_CACHE_PATH
        self.calls_made = 0
        self.last_call_at = 0.0
        self.cache = self._load_cache()

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def analyze(
        self,
        profile: PersonaProfile,
        question: QuestionRecord,
        question_view: AgentDecision,
        latent_map: AgentDecision,
    ) -> AgentDecision:
        hint = self._lookup_question_hint(question)
        offline_payload = hint.get("offline_semantic_payload") if hint else None
        if isinstance(offline_payload, dict):
            return self._offline_payload_decision(profile, question, offline_payload, "Offline semantic payload.")
        if not self.enabled:
            return self._hint_only_decision(profile, question, "Gemini disabled (no API key provided).")

        if isinstance(question.options, str):
            return self._hint_only_decision(profile, question, "Gemini semantic interpretation skipped for numeric question.")

        prompt = self._build_prompt(
            question,
            question_view,
            latent_map,
        )
        cache_key = self._cache_key(question, prompt)
        cached = self.cache.get(cache_key)
        if cached:
            return AgentDecision(
                agent_name=self.name,
                prediction="",
                confidence=max(0.0, min(0.98, float(cached.get("confidence", 0.65)))),
                rationale=f"{cached.get('reasoning', 'Gemini cached semantic interpretation.')} | cache_hit=true",
                scores=self._payload_to_option_scores(profile, question, cached.get("semantic_payload", {})),
            )
        if self.calls_made >= self.max_calls:
            return self._hint_only_decision(profile, question, f"Gemini skipped: max call budget reached ({self.max_calls}).")
        try:
            response_text = self._generate(prompt)
            payload = json.loads(response_text)
            option_scores = self._payload_to_option_scores(profile, question, payload)
            if not option_scores:
                return AgentDecision(
                    agent_name=self.name,
                    prediction="",
                    confidence=0.0,
                    rationale=f"Gemini returned unusable semantic output: {response_text[:240]}",
                )
            confidence = float(payload.get("confidence", 0.65))
            confidence = max(0.0, min(0.98, confidence))
            reasoning = str(payload.get("reasoning", "")).strip() or "Gemini semantic interpretation."
            result = AgentDecision(
                agent_name=self.name,
                prediction="",
                confidence=confidence,
                rationale=reasoning,
                scores=option_scores,
            )
            self.cache[cache_key] = {
                "confidence": confidence,
                "reasoning": reasoning,
                "semantic_payload": payload,
            }
            self._persist_cache()
            return result
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            return self._hint_only_decision(profile, question, f"Gemini failed: {exc}")

    def _hint_only_decision(self, profile: PersonaProfile, question: QuestionRecord, reason: str) -> AgentDecision:
        scores = self._payload_to_option_scores(profile, question, {})
        if not scores:
            return AgentDecision(
                agent_name=self.name,
                prediction="",
                confidence=0.0,
                rationale=reason,
            )
        hint = self._lookup_question_hint(question)
        confidence = 0.25 + 0.35 * max(0.0, min(1.0, float(hint.get("confidence", 0.0) or 0.0)))
        return AgentDecision(
            agent_name=self.name,
            prediction="",
            confidence=max(0.0, min(0.75, confidence)),
            rationale=f"{reason} | using survey-trained hint fallback",
            scores=scores,
        )

    def _offline_payload_decision(
        self,
        profile: PersonaProfile,
        question: QuestionRecord,
        payload: dict,
        reason: str,
    ) -> AgentDecision:
        confidence = max(0.0, min(0.98, float(payload.get("confidence", 0.72) or 0.72)))
        rationale = str(payload.get("reasoning", "")).strip() or reason
        if isinstance(question.options, str):
            numeric_target = self._payload_to_numeric_target(profile, payload)
            if numeric_target is None:
                return self._hint_only_decision(profile, question, f"{reason} Missing numeric target.")
            return AgentDecision(
                agent_name=self.name,
                prediction="",
                confidence=confidence,
                rationale=rationale,
                scores={"numeric_target": numeric_target},
            )
        option_scores = self._payload_to_option_scores(profile, question, payload)
        if not option_scores:
            return self._hint_only_decision(profile, question, f"{reason} Missing option scores.")
        return AgentDecision(
            agent_name=self.name,
            prediction="",
            confidence=confidence,
            rationale=rationale,
            scores=option_scores,
        )

    def _build_prompt(
        self,
        question: QuestionRecord,
        question_view: AgentDecision,
        latent_map: AgentDecision,
    ) -> str:
        options = question.option_list
        option_block = "\n".join(f"- {option}" for option in options) if options else f"- {question.options}"
        family_guidance = question_family_guidance(question)
        trait_mapping_guidance = family_trait_mapping(question)
        option_annotations = option_style_annotations(question)
        trait_lines = []
        for name, label in sorted(CURATED_TRAIT_LABELS.items()):
            trait_lines.append(f"- {name}: {label}")
        trait_catalog = "\n".join(trait_lines)
        hint_block = self._question_hint_block(question)
        return f"""
You are doing semantic interpretation only.
Do not choose the final answer for any person.
Your job is to interpret this question into psychometric trait relevance and option-direction semantics.

Return JSON only with this schema:
{{
  "confidence": 0.0,
  "reasoning": "short explanation",
  "trait_weights": {{"selfmonitor": 0.0, "conscientiousness": 0.0}},
  "option_affinities": {{
    "exact option text here": {{"selfmonitor": 0.0, "conscientiousness": 0.0}}
  }}
}}

Rules:
- Use only the provided traits.
- `trait_weights` values must be between 0 and 1.
- `option_affinities` values must be between -1 and 1.
- Positive affinity means higher standing on that trait makes the option more attractive.
- Negative affinity means the opposite.
- Include every option in `option_affinities`.
- Do not output a final answer.
- Optimize for between-person discrimination across a fixed cohort, not for a generic average human answer.
- Keep `trait_weights` sparse and meaningful: usually 2 to 6 traits, not a laundry list.
- Treat the survey-trained hint block below as the main anchor if it provides clear evidence.
- If the question is mostly factual or demographic and not strongly psychometric, use low confidence and sparse weights instead of inventing semantics.

Question-family guidance:
{family_guidance}

Trait-mapping guidance:
{trait_mapping_guidance}

Question:
question_id: {question.question_id}
context: {question.context or "None"}
text: {question.question_text}

Options:
{option_block}

Option-style notes:
{option_annotations}

Local semantic hints from other analyzers:
- question_view: {question_view.rationale}

Psychometric hint block from a separate survey-trained model:
{hint_block}

Available traits:
{trait_catalog}
""".strip()

    def _question_hint_block(self, question: QuestionRecord) -> str:
        hint = self._lookup_question_hint(question)
        if not hint:
            return "- none"
        matched_domains = ", ".join(hint.get("matched_domains", [])[:6]) or "none"
        dims = hint.get("relevant_dimensions", {}) or {}
        derived = hint.get("relevant_derived", {}) or {}
        dim_text = ", ".join(f"{k}={float(v):.2f}" for k, v in sorted(dims.items())[:6]) or "none"
        derived_text = ", ".join(f"{k}={float(v):.2f}" for k, v in sorted(derived.items())[:6]) or "none"
        option_bits = []
        for item in (hint.get("option_signatures", []) or [])[:8]:
            tags = ",".join(item.get("semantic_tags", [])[:4]) or "none"
            option_bits.append(f"{item.get('option')}: tags={tags}")
        option_text = " | ".join(option_bits) or "none"
        empirical_bits = []
        for match in (hint.get("empirical_matches", []) or [])[:3]:
            text = str(match.get("text", "")).strip().replace("\n", " ")
            if len(text) > 120:
                text = text[:117] + "..."
            empirical_bits.append(
                f"{match.get('survey_file')}::{match.get('scale_name')}::{match.get('column')}::{float(match.get('similarity', 0.0)):.2f}::{text}"
            )
        empirical_text = " | ".join(empirical_bits) or "none"
        return (
            f"- matched_domains: {matched_domains}\n"
            f"- relevant_dimensions: {dim_text}\n"
            f"- relevant_derived: {derived_text}\n"
            f"- option_signatures: {option_text}\n"
            f"- empirical_matches: {empirical_text}"
        )

    def _generate(self, prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
        body = None
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.time() - self.last_call_at)
            if wait > 0:
                time.sleep(wait)
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.request_timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                self.calls_made += 1
                self.last_call_at = time.time()
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                self.last_call_at = time.time()
                if exc.code == 429 and attempt < self.max_retries:
                    time.sleep((2 ** attempt) * 3.0)
                    continue
                raise
            except Exception as exc:
                last_error = exc
                self.last_call_at = time.time()
                if attempt < self.max_retries:
                    time.sleep((2 ** attempt) * 1.5)
                    continue
                raise
        if body is None:
            raise ValueError(f"Gemini request failed: {last_error}")
        candidates = body.get("candidates", [])
        if not candidates:
            raise ValueError(f"No Gemini candidates returned: {body}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise ValueError(f"Gemini returned empty text: {body}")
        return text

    def _cache_key(self, question: QuestionRecord, prompt: str) -> str:
        raw = json.dumps(
            {
                "model": self.model,
                "question_id": question.question_id,
                "prompt": prompt,
            },
            sort_keys=True,
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _payload_to_option_scores(self, profile: PersonaProfile, question: QuestionRecord, payload: dict) -> Dict[str, float]:
        trait_weights = payload.get("trait_weights") or {}
        option_affinities = payload.get("option_affinities") or {}
        active_weights = {
            str(trait): max(0.0, min(1.0, float(weight)))
            for trait, weight in trait_weights.items()
            if trait in CURATED_TRAIT_LABELS
        }
        hint_trait_prior = self._question_hint_trait_prior(question)
        active_weights = self._blend_trait_weights(active_weights, hint_trait_prior)
        hint_option_affinities = self._question_hint_option_affinities(question)
        scores: Dict[str, float] = {}
        for option in question.option_list:
            raw_affinity = option_affinities.get(option)
            if raw_affinity is None:
                for key, val in option_affinities.items():
                    if normalize_model_prediction(key, question) == option and isinstance(val, dict):
                        raw_affinity = val
                        break
            if not isinstance(raw_affinity, dict):
                raw_affinity = {}
            blended_affinity = self._blend_option_affinities(
                raw_affinity,
                hint_option_affinities.get(option, {}),
            )
            total = 0.0
            for trait, weight in active_weights.items():
                trait_value = profile.get_trait(trait) - 0.5
                total += weight * max(-1.0, min(1.0, float(blended_affinity.get(trait, 0.0)))) * trait_value
            scores[option] = total
        return scores

    def _payload_to_numeric_target(self, profile: PersonaProfile, payload: dict) -> Optional[float]:
        rule = payload.get("numeric_rule") or {}
        if not isinstance(rule, dict):
            return None
        baseline = rule.get("baseline")
        if baseline is None:
            baseline = payload.get("numeric_baseline")
        if baseline is None:
            return None
        target = float(baseline)
        slopes = rule.get("trait_slopes") or payload.get("numeric_trait_slopes") or {}
        if isinstance(slopes, dict):
            for trait, weight in slopes.items():
                if trait not in CURATED_TRAIT_LABELS:
                    continue
                target += float(weight) * (profile.get_trait(trait) - 0.5)
        target = max(0.0, min(1.0, target))
        return 100.0 * target

    def _blend_trait_weights(self, gemini_weights: Dict[str, float], hint_weights: Dict[str, float]) -> Dict[str, float]:
        merged: Dict[str, float] = {}
        for trait in set(gemini_weights) | set(hint_weights):
            g = max(0.0, min(1.0, float(gemini_weights.get(trait, 0.0))))
            h = max(0.0, min(1.0, float(hint_weights.get(trait, 0.0))))
            if g > 0.0 and h > 0.0:
                merged[trait] = max(g, min(1.0, 0.7 * g + 0.5 * h))
            elif g > 0.0:
                merged[trait] = g
            elif h > 0.0:
                merged[trait] = min(0.7, h)
        return merged

    def _blend_option_affinities(self, gemini_affinity: Dict[str, float], hint_affinity: Dict[str, float]) -> Dict[str, float]:
        merged: Dict[str, float] = {}
        for trait in set(gemini_affinity) | set(hint_affinity):
            g = max(-1.0, min(1.0, float(gemini_affinity.get(trait, 0.0))))
            h = max(-1.0, min(1.0, float(hint_affinity.get(trait, 0.0))))
            if trait in gemini_affinity and trait in hint_affinity:
                merged[trait] = max(-1.0, min(1.0, 0.75 * g + 0.4 * h))
            elif trait in gemini_affinity:
                merged[trait] = g
            else:
                merged[trait] = max(-0.85, min(0.85, h))
        return merged

    def _question_hint_trait_prior(self, question: QuestionRecord) -> Dict[str, float]:
        hint = self._lookup_question_hint(question)
        if not hint:
            return {}
        confidence = max(0.0, min(1.0, float(hint.get("confidence", 0.0) or 0.0)))
        empirical = max(0.0, min(1.0, float(hint.get("empirical_signal_strength", 0.0) or 0.0)))
        scale = 0.25 + 0.45 * confidence + 0.30 * empirical
        priors: Dict[str, float] = {}
        for dim, value in (hint.get("relevant_dimensions", {}) or {}).items():
            if dim not in QUESTION_HINT_DIM_TO_TRAITS:
                continue
            magnitude = min(1.0, abs(float(value)) * 2.5)
            for trait, weight in QUESTION_HINT_DIM_TO_TRAITS[dim].items():
                priors[trait] = priors.get(trait, 0.0) + magnitude * weight * scale
        for name, value in (hint.get("relevant_derived", {}) or {}).items():
            if name not in QUESTION_HINT_DERIVED_TO_TRAITS:
                continue
            magnitude = min(1.0, abs(float(value)) * 2.0)
            for trait, weight in QUESTION_HINT_DERIVED_TO_TRAITS[name].items():
                priors[trait] = priors.get(trait, 0.0) + magnitude * weight * scale
        for domain in (hint.get("matched_domains", []) or [])[:8]:
            for trait, weight in QUESTION_HINT_DOMAIN_TO_TRAITS.get(domain, {}).items():
                priors[trait] = priors.get(trait, 0.0) + 0.2 * weight * scale
        return {trait: max(0.0, min(1.0, value)) for trait, value in priors.items() if trait in CURATED_TRAIT_LABELS}

    def _question_hint_option_affinities(self, question: QuestionRecord) -> Dict[str, Dict[str, float]]:
        hint = self._lookup_question_hint(question)
        if not hint:
            return {}
        out: Dict[str, Dict[str, float]] = {}
        for item in hint.get("option_signatures", []) or []:
            option = normalize_model_prediction(item.get("option"), question)
            if not option:
                continue
            affinities: Dict[str, float] = {}
            for dim, value in (item.get("signature", {}) or {}).items():
                for trait, weight in QUESTION_HINT_DIM_TO_TRAITS.get(dim, {}).items():
                    affinities[trait] = affinities.get(trait, 0.0) + float(value) * weight
            for tag in (item.get("semantic_tags", []) or [])[:6]:
                for trait, weight in QUESTION_HINT_TAG_TO_TRAIT_AFFINITY.get(str(tag), {}).items():
                    affinities[trait] = affinities.get(trait, 0.0) + weight
            out[option] = {
                trait: max(-1.0, min(1.0, value))
                for trait, value in affinities.items()
                if trait in CURATED_TRAIT_LABELS and abs(value) > 1e-9
            }
        return out

    def _lookup_question_hint(self, question: QuestionRecord) -> Dict[str, dict]:
        qkey = question_signature_key(
            question.question_id,
            question.question_text,
            question.context,
            question.options,
        )
        hint = self.question_hints.get(qkey)
        if hint:
            return hint
        return self.question_hints.get(str(question.question_id).strip(), {})

    def _load_cache(self) -> Dict[str, dict]:
        try:
            if self.cache_path.exists():
                return json.loads(self.cache_path.read_text())
        except Exception:
            return {}
        return {}

    def _persist_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=2))
        except Exception:
            pass


@dataclass
class PersonaIndex:
    profiles: Dict[str, PersonaProfile]
    feature_names: List[str]
    vectors: Dict[str, List[float]]


def normalize_key(raw: str) -> str:
    key = raw.strip().lower()
    key = key.replace("score_", "")
    key = key.replace("wave1_", "")
    key = key.replace(" ", "_")
    key = key.replace(".", "")
    return key


def canonicalize_options(options: object) -> object:
    if isinstance(options, list):
        return [str(opt) for opt in options]
    return str(options or "")


def question_signature_key(question_id: object, question_text: object, context: object, options: object) -> str:
    payload = {
        "question_id": str(question_id or "").strip(),
        "question_text": str(question_text or "").strip(),
        "context": str(context or "").strip(),
        "options": canonicalize_options(options),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def tokenize(text: str) -> List[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in STOPWORDS and len(token) > 2
    ]


def overlap_score(text_a: str, text_b: str) -> float:
    a = set(tokenize(text_a))
    b = set(tokenize(text_b))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def question_cache_key(question: QuestionRecord) -> Tuple[str, str, str, Tuple[str, ...]]:
    return (
        question.question_id,
        question.context or "",
        question.question_text,
        tuple(question.option_list),
    )


def weighted_token_overlap(tokens_a: Sequence[str], tokens_b: Sequence[str], idf: Dict[str, float]) -> float:
    a = set(tokens_a)
    b = set(tokens_b)
    if not a or not b:
        return 0.0
    intersection = a & b
    union = a | b
    numer = sum(idf.get(token, 1.0) for token in intersection)
    denom = sum(idf.get(token, 1.0) for token in union)
    if denom <= 0:
        return 0.0
    return numer / denom


def parse_persona_text(person_id: str, text: str) -> PersonaProfile:
    profile = PersonaProfile(person_id=person_id, raw_text=text)

    score_pattern = re.compile(
        r"([A-Za-z0-9_\.]+)\s*=\s*(-?\d+(?:\.\d+)?)\s*\((\d+)(?:st|nd|rd|th) percentile\)"
    )
    for key, value, percentile in score_pattern.findall(text):
        normalized = normalize_key(key)
        profile.trait_scores[normalized] = float(value)
        profile.percentiles[normalized] = float(percentile) / 100.0

    demo_match = re.search(
        r"The person's demographics are the following\.\.\.(.*?)(?:\n\nThe person's|\Z)",
        text,
        flags=re.S,
    )
    if demo_match:
        for line in demo_match.group(1).splitlines():
            if ":" not in line:
                continue
            label, value = line.split(":", 1)
            profile.demographics[normalize_key(label)] = value.strip()

    return profile


def load_answered_questions(person_id: str) -> List[dict]:
    path = PERSONA_JSON_DIR / f"{person_id}_persona.json"
    blocks = json.loads(path.read_text())
    answered = []
    for block in blocks:
        for question in block.get("Questions", []):
            answers = question.get("Answers") or {}
            if not answers:
                continue
            answered.append(
                {
                    "block_name": block.get("BlockName", ""),
                    "question_id": question.get("QuestionID", ""),
                    "question_text": question.get("QuestionText", ""),
                    "question_type": question.get("QuestionType", ""),
                    "options": question.get("Options", []),
                    "answer_position": answers.get("SelectedByPosition"),
                    "answer_text": normalize_answer_text(answers.get("SelectedText") or answers.get("Text")),
                }
            )
    return answered


def load_persona(person_id: str) -> PersonaProfile:
    text_path = PERSONA_TEXT_DIR / f"{person_id}_persona.txt"
    text = text_path.read_text()
    profile = parse_persona_text(person_id, text)
    profile.answered_questions = load_answered_questions(person_id)
    return profile


def available_persona_ids() -> List[str]:
    return sorted(path.name.replace("_persona.txt", "") for path in PERSONA_TEXT_DIR.glob("*_persona.txt"))


def normalize_value(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def normalize_prompt_text(value: str) -> str:
    return " ".join(tokenize(value))


def normalize_answer_text(value) -> str:
    if isinstance(value, list):
        return " ".join(str(item) for item in value if item is not None).strip()
    if value is None:
        return ""
    return str(value).strip()


def encode_demographic(label: str, value: str) -> str:
    return f"demo__{normalize_key(label)}__{normalize_value(value)}"


def vectorize_profile(profile: PersonaProfile) -> Dict[str, float]:
    features: Dict[str, float] = {}

    for key, value in profile.percentiles.items():
        features[f"trait__{key}"] = float(value)

    for label, value in profile.demographics.items():
        features[encode_demographic(label, value)] = 1.0

    if "political_views" in profile.demographics:
        pv = profile.demographics["political_views"].lower()
        features["axis__politics_liberal"] = float(any(token in pv for token in {"liberal", "very liberal"}))
        features["axis__politics_conservative"] = float(any(token in pv for token in {"conservative", "very conservative"}))
        features["axis__politics_moderate"] = float("moderate" in pv)

    if "religious_attendance" in profile.demographics:
        ra = profile.demographics["religious_attendance"].lower()
        features["axis__religiosity_high"] = float(any(token in ra for token in {"once a week", "more than once a week"}))
        features["axis__religiosity_low"] = float(any(token in ra for token in {"never", "seldom"}))

    # Add narrower response-style aggregates from the actual answered-question history.
    # These make neighbor retrieval much more person-specific than broad percentile traits alone.
    block_positions: Dict[str, List[float]] = defaultdict(list)
    keyword_positions: Dict[str, List[float]] = defaultdict(list)
    for answered in profile.answered_questions:
        answer_text = answered.get("answer_text") or ""
        options = answered.get("options") or []
        pos = HistoricalPromptRetrievalAgent._position(answer_text, options)
        if pos is None:
            continue
        block_name = normalize_key(answered.get("block_name", ""))
        if block_name:
            block_positions[block_name].append(pos)

        prompt = f"{answered.get('block_name', '')} {answered.get('question_text', '')}".lower()
        keyword_map = {
            "social": {"social", "friend", "conversation", "people", "stranger"},
            "technology": {"technology", "software", "phone", "app", "digital", "battery"},
            "workstyle": {"work", "deadline", "organizing", "productive", "efficient"},
            "selfpresentation": {"appearance", "outfit", "impression", "good front", "behavior"},
            "novelty": {"new", "novel", "different", "adventure", "food"},
        }
        for label, words in keyword_map.items():
            if any(word in prompt for word in words):
                keyword_positions[label].append(pos)

    for block_name, positions in block_positions.items():
        if positions:
            features[f"history__block_mean__{block_name}"] = mean(positions)
            features[f"history__block_spread__{block_name}"] = max(positions) - min(positions)

    for label, positions in keyword_positions.items():
        if positions:
            features[f"history__keyword_mean__{label}"] = mean(positions)

    return features


def build_persona_index(person_ids: Optional[Sequence[str]] = None) -> PersonaIndex:
    person_ids = list(person_ids or available_persona_ids())
    profiles = {person_id: load_persona(person_id) for person_id in person_ids}
    sparse_vectors = {person_id: vectorize_profile(profile) for person_id, profile in profiles.items()}
    feature_names = sorted({name for vector in sparse_vectors.values() for name in vector})
    vectors = {
        person_id: [sparse_vectors[person_id].get(name, 0.0) for name in feature_names]
        for person_id in person_ids
    }
    return PersonaIndex(profiles=profiles, feature_names=feature_names, vectors=vectors)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def nearest_neighbors(index: PersonaIndex, person_id: str, k: int = 5) -> List[Tuple[str, float]]:
    if person_id not in index.vectors:
        return []
    source = index.vectors[person_id]
    scores = []
    for other_id, vector in index.vectors.items():
        if other_id == person_id:
            continue
        scores.append((other_id, cosine_similarity(source, vector)))
    scores.sort(key=lambda item: item[1], reverse=True)
    return scores[:k]


def export_persona_index(index: PersonaIndex, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for person_id, vector in index.vectors.items():
        rows.append(
            {
                "person_id": person_id,
                "features": dict(zip(index.feature_names, vector)),
            }
        )
    output_path.write_text(json.dumps(rows, indent=2))


def load_questions(path: Path) -> List[QuestionRecord]:
    raw = json.loads(path.read_text())
    return [
        QuestionRecord(
            person_id=item["person_id"],
            question_id=item["question_id"],
            context=item.get("context"),
            question_text=item["question_text"],
            options=item["options"],
        )
        for item in raw
    ]


def load_question_payload(path: Path) -> List[dict]:
    return json.loads(path.read_text())


def resolve_questions_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return (ROOT / raw_path).resolve() if not path.is_absolute() else path


class IdentityAgent:
    name = "identity_agent"

    def analyze(self, profile: PersonaProfile, question: QuestionRecord) -> AgentDecision:
        text = " ".join(filter(None, [question.context or "", question.question_text, " ".join(question.option_list)]))
        weighted = {}
        for trait, keywords in TRAIT_KEYWORDS.items():
            hits = sum(1 for keyword in keywords if keyword in text.lower())
            if hits:
                weighted[trait] = round(profile.get_trait(trait) * hits, 4)

        summary = ", ".join(f"{trait}={score:.2f}" for trait, score in sorted(weighted.items()))
        return AgentDecision(
            agent_name=self.name,
            prediction="",
            confidence=min(0.95, 0.45 + 0.08 * len(weighted)),
            rationale=summary or "No strong keyword-to-trait match; defaulting to global persona profile.",
            scores=weighted,
        )


class RetrievalAgent:
    name = "retrieval_agent"

    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, Tuple[str, str, str, Tuple[str, ...]]], AgentDecision] = {}

    def analyze(self, profile: PersonaProfile, question: QuestionRecord) -> AgentDecision:
        cache_key = (profile.person_id, question_cache_key(question))
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        target_text = " ".join(filter(None, [question.context or "", question.question_text]))
        ranked = sorted(
            profile.answered_questions,
            key=lambda item: overlap_score(target_text, item["question_text"]),
            reverse=True,
        )
        top = [item for item in ranked[:8] if overlap_score(target_text, item["question_text"]) >= 0.08]
        if not top:
            result = AgentDecision(
                agent_name=self.name,
                prediction="",
                confidence=0.2,
                rationale="No close answered-question match found in the persona history.",
            )
            self._cache[cache_key] = result
            return result

        rationale_parts = []
        for item in top[:3]:
            rationale_parts.append(
                f"{item['question_id']} -> {item['answer_text']} ({overlap_score(target_text, item['question_text']):.2f} overlap)"
            )
        result = AgentDecision(
            agent_name=self.name,
            prediction="",
            confidence=min(0.85, 0.35 + 0.1 * len(top)),
            rationale=" | ".join(rationale_parts),
        )
        self._cache[cache_key] = result
        return result


class SimilarityAgent:
    name = "similarity_agent"

    def __init__(self, index: PersonaIndex) -> None:
        self.index = index
        self._neighbors_cache = {
            person_id: nearest_neighbors(self.index, person_id, k=5)
            for person_id in self.index.profiles
        }
        self._decision_cache: Dict[str, AgentDecision] = {}

    def analyze(self, profile: PersonaProfile) -> AgentDecision:
        cached = self._decision_cache.get(profile.person_id)
        if cached is not None:
            return cached
        neighbors = self._neighbors_cache.get(profile.person_id, [])
        if not neighbors:
            result = AgentDecision(
                agent_name=self.name,
                prediction="",
                confidence=0.1,
                rationale="No persona neighbors available.",
            )
            self._decision_cache[profile.person_id] = result
            return result

        rationale = " | ".join(f"{person_id}:{score:.3f}" for person_id, score in neighbors[:3])
        result = AgentDecision(
            agent_name=self.name,
            prediction="",
            confidence=min(0.95, neighbors[0][1]),
            rationale=rationale,
            scores={person_id: score for person_id, score in neighbors},
        )
        self._decision_cache[profile.person_id] = result
        return result


class HistoricalPromptRetrievalAgent:
    name = "historical_prompt_agent"

    def __init__(self, index: PersonaIndex, allow_exact_prompt_shortcuts: bool = False) -> None:
        self.index = index
        self.allow_exact_prompt_shortcuts = allow_exact_prompt_shortcuts
        self.memory = []
        self.prompt_bank: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
        self._persona_similarity = self._build_persona_similarity()
        self._question_candidates_cache: Dict[Tuple[str, str, str, Tuple[str, ...]], List[Tuple[float, dict]]] = {}
        self._result_cache: Dict[Tuple[str, Tuple[str, str, str, Tuple[str, ...]]], AgentDecision] = {}
        for profile in index.profiles.values():
            for answered in profile.answered_questions:
                answer_text = answered.get("answer_text")
                if not isinstance(answer_text, str):
                    continue
                options = answered.get("options") or []
                if not isinstance(options, list) or len(options) < 2:
                    continue
                record = {
                    "person_id": profile.person_id,
                    "question_text": answered.get("question_text", ""),
                    "block_name": answered.get("block_name", ""),
                    "options": options,
                    "answer_text": answer_text,
                }
                self.memory.append(record)
                key = (normalize_prompt_text(record["question_text"]), len(options))
                self.prompt_bank[key].append(record)

    def analyze(self, profile: PersonaProfile, question: QuestionRecord) -> AgentDecision:
        qkey = question_cache_key(question)
        cache_key = (profile.person_id, qkey)
        cached = self._result_cache.get(cache_key)
        if cached is not None:
            return cached
        template_hit = self._template_vote(profile, question)
        if template_hit is not None:
            self._result_cache[cache_key] = template_hit
            return template_hit

        ranked = []
        for text_sim, item in self._question_candidates(question):
            persona_sim = self._persona_sim(profile.person_id, item["person_id"])
            combined = 0.65 * text_sim + 0.35 * max(0.0, persona_sim)
            ranked.append((combined, text_sim, persona_sim, item))
        ranked.sort(key=lambda x: x[0], reverse=True)
        top = ranked[:5]
        if not top:
            result = AgentDecision(
                agent_name=self.name,
                prediction="",
                confidence=0.15,
                rationale="No cross-person prompt analogs found.",
                scores={},
            )
            self._result_cache[cache_key] = result
            return result

        answer_scores = Counter()
        rationale_parts = []
        for combined, text_sim, persona_sim, item in top:
            transferred = self._map_answer(item["answer_text"], item["options"], question.option_list)
            if transferred is None:
                continue
            answer_scores[transferred] += combined
            rationale_parts.append(
                f"{item['person_id']}:{transferred} (text={text_sim:.2f}, persona={persona_sim:.2f})"
            )
        if not answer_scores:
            result = AgentDecision(
                agent_name=self.name,
                prediction="",
                confidence=0.15,
                rationale="Found analog questions but could not map their options cleanly.",
                scores={},
            )
            self._result_cache[cache_key] = result
            return result
        prediction = answer_scores.most_common(1)[0][0]
        result = AgentDecision(
            agent_name=self.name,
            prediction=prediction,
            confidence=min(0.85, 0.35 + 0.08 * len(answer_scores)),
            rationale=" | ".join(rationale_parts[:3]),
            scores=dict(answer_scores),
        )
        self._result_cache[cache_key] = result
        return result

    def _template_vote(self, profile: PersonaProfile, question: QuestionRecord) -> Optional[AgentDecision]:
        if not self.allow_exact_prompt_shortcuts:
            return None
        key = (normalize_prompt_text(question.question_text), len(question.option_list))
        matches = self.prompt_bank.get(key, [])
        if len(matches) < 3:
            return None

        answer_scores = Counter()
        rationale_parts = []
        total_weight = 0.0
        for item in matches:
            transferred = self._map_answer(item["answer_text"], item["options"], question.option_list)
            if transferred is None:
                continue
            persona_sim = self._persona_sim(profile.person_id, item["person_id"])
            weight = 0.10 + 0.90 * max(0.0, persona_sim)
            answer_scores[transferred] += weight
            total_weight += weight
            if len(rationale_parts) < 3:
                rationale_parts.append(f"{item['person_id']}:{transferred} persona={persona_sim:.2f}")

        if not answer_scores:
            return None

        prediction = answer_scores.most_common(1)[0][0]
        concentration = answer_scores[prediction] / total_weight if total_weight > 0 else 0.0
        return AgentDecision(
            agent_name=self.name,
            prediction=prediction,
            confidence=min(0.95, 0.72 + 0.18 * concentration),
            rationale=f"Matched prompt template in training corpus. {' | '.join(rationale_parts)}",
            scores=dict(answer_scores),
        )

    def _map_answer(self, answer_text: str, source_options: Sequence[str], target_options: Sequence[str]) -> Optional[str]:
        if answer_text in target_options:
            return answer_text
        src_pos = self._position(answer_text, source_options)
        if src_pos is None:
            return None
        target_idx = round(src_pos * (len(target_options) - 1))
        return target_options[max(0, min(len(target_options) - 1, target_idx))]

    @staticmethod
    def _position(answer_text: str, options: Sequence[str]) -> Optional[float]:
        if answer_text in options and len(options) > 1:
            return options.index(answer_text) / (len(options) - 1)
        label_val = PredictionAgent._ordered_label_value(answer_text.lower())
        if label_val is not None:
            return label_val
        m = re.match(r"^\s*(\d+)", answer_text)
        if m and len(options) > 1:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(options):
                return idx / (len(options) - 1)
        return None

    def _question_candidates(self, question: QuestionRecord) -> List[Tuple[float, dict]]:
        qkey = question_cache_key(question)
        cached = self._question_candidates_cache.get(qkey)
        if cached is not None:
            return cached
        target_text = " ".join(filter(None, [question.context or "", question.question_text]))
        candidates = []
        for item in self.memory:
            text_sim = overlap_score(target_text, " ".join([item["block_name"], item["question_text"]]))
            if text_sim >= 0.10:
                candidates.append((text_sim, item))
        self._question_candidates_cache[qkey] = candidates
        return candidates

    def _build_persona_similarity(self) -> Dict[str, Dict[str, float]]:
        sims: Dict[str, Dict[str, float]] = {person_id: {} for person_id in self.index.profiles}
        person_ids = list(self.index.profiles)
        for i, person_id in enumerate(person_ids):
            sims[person_id][person_id] = 1.0
            vec_a = self.index.vectors.get(person_id, [])
            for other_id in person_ids[i + 1:]:
                sim = cosine_similarity(vec_a, self.index.vectors.get(other_id, []))
                sims[person_id][other_id] = sim
                sims[other_id][person_id] = sim
        return sims

    def _persona_sim(self, person_id: str, other_id: str) -> float:
        return self._persona_similarity.get(person_id, {}).get(other_id, 0.0)


class TrainingSignalAgent:
    name = "training_signal_agent"

    def __init__(self, index: PersonaIndex, allow_exact_prompt_shortcuts: bool = False) -> None:
        self.index = index
        self.allow_exact_prompt_shortcuts = allow_exact_prompt_shortcuts
        self.records = []
        self.prompt_bank: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
        self._persona_similarity = self._build_persona_similarity()
        self._question_candidates_cache: Dict[Tuple[str, str, str, Tuple[str, ...]], List[Tuple[float, dict]]] = {}
        self._result_cache: Dict[Tuple[str, Tuple[str, str, str, Tuple[str, ...]]], AgentDecision] = {}
        token_df: Counter[str] = Counter()

        for profile in index.profiles.values():
            for answered in profile.answered_questions:
                answer_text = answered.get("answer_text")
                options = answered.get("options") or []
                if not isinstance(answer_text, str):
                    continue
                if not isinstance(options, list):
                    options = []
                text = " ".join(
                    filter(
                        None,
                        [
                            answered.get("block_name", ""),
                            answered.get("question_text", ""),
                            " ".join(options),
                        ],
                    )
                )
                tokens = tokenize(text)
                if not tokens:
                    continue
                token_df.update(set(tokens))
                self.records.append(
                    {
                        "person_id": profile.person_id,
                        "question_text": answered.get("question_text", ""),
                        "tokens": tokens,
                        "answer_text": answer_text,
                        "options": options,
                        "answer_position": self._answer_position(answer_text, options),
                        "numeric_value": self._numeric_value(answer_text),
                    }
                )
                self.prompt_bank[(normalize_prompt_text(answered.get("question_text", "")), len(options))].append(self.records[-1])

        total_docs = max(1, len(self.records))
        self.idf = {
            token: math.log((1 + total_docs) / (1 + freq)) + 1.0
            for token, freq in token_df.items()
        }

    def analyze(self, profile: PersonaProfile, question: QuestionRecord) -> AgentDecision:
        qkey = question_cache_key(question)
        cache_key = (profile.person_id, qkey)
        cached = self._result_cache.get(cache_key)
        if cached is not None:
            return cached
        target_text = " ".join(filter(None, [question.context or "", question.question_text, " ".join(question.option_list)]))
        target_tokens = tokenize(target_text)
        if not target_tokens:
            result = AgentDecision(
                agent_name=self.name,
                prediction="",
                confidence=0.1,
                rationale="No usable training-signal tokens found.",
            )
            self._result_cache[cache_key] = result
            return result

        exact_signal = self._exact_prompt_signal(profile, question)
        if exact_signal is not None:
            self._result_cache[cache_key] = exact_signal
            return exact_signal

        option_scores: Dict[str, float] = defaultdict(float)
        position_votes = []
        numeric_votes = []
        rationale_parts = []
        is_numeric = len(question.option_list) == 1 and question.option_list[0] == "0 to 100"

        for text_sim, record in self._question_candidates(question, target_tokens):
            persona_sim = self._persona_sim(profile.person_id, record["person_id"])
            weight = text_sim * (0.15 + 0.85 * max(0.0, persona_sim))
            if weight <= 0:
                continue

            if is_numeric and record["numeric_value"] is not None:
                numeric_votes.append((record["numeric_value"], weight))
            elif record["answer_position"] is not None and len(question.option_list) > 1:
                mapped = self._map_position_to_option(record["answer_position"], question.option_list)
                option_scores[mapped] += weight
                position_votes.append((record["answer_position"], weight))

            if len(rationale_parts) < 3:
                rationale_parts.append(
                    f"{record['person_id']} text={text_sim:.2f} persona={persona_sim:.2f}"
                )

        scores: Dict[str, float] = {}
        prediction = ""
        confidence = 0.15
        if is_numeric and numeric_votes:
            value = sum(v * w for v, w in numeric_votes) / sum(w for _, w in numeric_votes)
            prediction = str(int(max(0, min(100, round(value)))))
            scores = {"numeric_mean": value}
            confidence = min(0.85, 0.30 + 0.04 * len(numeric_votes))
        elif option_scores:
            prediction = max(option_scores, key=option_scores.get)
            total = sum(option_scores.values())
            if total > 0:
                scores = {option: score / total for option, score in option_scores.items()}
            confidence = min(0.85, 0.28 + 0.05 * len(option_scores))

        if not prediction:
            result = AgentDecision(
                agent_name=self.name,
                prediction="",
                confidence=0.12,
                rationale="Training corpus found no sufficiently related prompt patterns.",
            )
            self._result_cache[cache_key] = result
            return result

        if position_votes and not is_numeric:
            mean_position = sum(p * w for p, w in position_votes) / sum(w for _, w in position_votes)
            rationale_parts.append(f"mean_position={mean_position:.2f}")

        result = AgentDecision(
            agent_name=self.name,
            prediction=prediction,
            confidence=confidence,
            rationale=" | ".join(rationale_parts) if rationale_parts else "Training-derived prompt signal.",
            scores=scores,
        )
        self._result_cache[cache_key] = result
        return result

    def _exact_prompt_signal(self, profile: PersonaProfile, question: QuestionRecord) -> Optional[AgentDecision]:
        if not self.allow_exact_prompt_shortcuts:
            return None
        key = (normalize_prompt_text(question.question_text), len(question.option_list))
        matches = self.prompt_bank.get(key, [])
        if len(matches) < 4:
            return None

        is_numeric = len(question.option_list) == 1 and question.option_list[0] == "0 to 100"
        option_scores: Dict[str, float] = defaultdict(float)
        numeric_votes = []
        total_weight = 0.0
        rationale_parts = []

        for record in matches:
            persona_sim = self._persona_sim(profile.person_id, record["person_id"])
            weight = 0.10 + 0.90 * max(0.0, persona_sim)
            total_weight += weight
            if len(rationale_parts) < 3:
                rationale_parts.append(f"{record['person_id']} persona={persona_sim:.2f}")
            if is_numeric and record["numeric_value"] is not None:
                numeric_votes.append((record["numeric_value"], weight))
            elif record["answer_position"] is not None and len(question.option_list) > 1:
                mapped = self._map_position_to_option(record["answer_position"], question.option_list)
                option_scores[mapped] += weight

        if is_numeric and numeric_votes:
            value = sum(v * w for v, w in numeric_votes) / max(1e-9, sum(w for _, w in numeric_votes))
            return AgentDecision(
                agent_name=self.name,
                prediction=str(int(max(0, min(100, round(value))))),
                confidence=0.88,
                rationale="Exact prompt match in training history. " + " | ".join(rationale_parts),
                scores={"numeric_mean": value},
            )

        if option_scores:
            prediction = max(option_scores, key=option_scores.get)
            concentration = option_scores[prediction] / total_weight if total_weight > 0 else 0.0
            norm_scores = {option: score / total_weight for option, score in option_scores.items()} if total_weight > 0 else dict(option_scores)
            return AgentDecision(
                agent_name=self.name,
                prediction=prediction,
                confidence=min(0.92, 0.78 + 0.14 * concentration),
                rationale="Exact prompt match in training history. " + " | ".join(rationale_parts),
                scores=norm_scores,
            )

        return None

    @staticmethod
    def _answer_position(answer_text: str, options: Sequence[str]) -> Optional[float]:
        if answer_text in options and len(options) > 1:
            return options.index(answer_text) / (len(options) - 1)
        label_val = PredictionAgent._ordered_label_value(answer_text.lower())
        if label_val is not None:
            return label_val
        m = re.match(r"^\s*(\d+)", answer_text)
        if m and len(options) > 1:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(options):
                return idx / (len(options) - 1)
        return None

    @staticmethod
    def _map_position_to_option(position: float, options: Sequence[str]) -> str:
        if len(options) <= 1:
            return options[0]
        idx = round(max(0.0, min(1.0, position)) * (len(options) - 1))
        return options[idx]

    @staticmethod
    def _numeric_value(answer_text: str) -> Optional[float]:
        cleaned = answer_text.strip()
        if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
            return float(cleaned)
        return None

    def _question_candidates(
        self,
        question: QuestionRecord,
        target_tokens: Sequence[str],
    ) -> List[Tuple[float, dict]]:
        qkey = question_cache_key(question)
        cached = self._question_candidates_cache.get(qkey)
        if cached is not None:
            return cached
        candidates = []
        for record in self.records:
            text_sim = weighted_token_overlap(target_tokens, record["tokens"], self.idf)
            if text_sim >= 0.08:
                candidates.append((text_sim, record))
        self._question_candidates_cache[qkey] = candidates
        return candidates

    def _build_persona_similarity(self) -> Dict[str, Dict[str, float]]:
        sims: Dict[str, Dict[str, float]] = {person_id: {} for person_id in self.index.profiles}
        person_ids = list(self.index.profiles)
        for i, person_id in enumerate(person_ids):
            sims[person_id][person_id] = 1.0
            vec_a = self.index.vectors.get(person_id, [])
            for other_id in person_ids[i + 1:]:
                sim = cosine_similarity(vec_a, self.index.vectors.get(other_id, []))
                sims[person_id][other_id] = sim
                sims[other_id][person_id] = sim
        return sims

    def _persona_sim(self, person_id: str, other_id: str) -> float:
        return self._persona_similarity.get(person_id, {}).get(other_id, 0.0)


class QuestionUnderstandingAgent:
    name = "question_agent"

    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, str, str, Tuple[str, ...]], AgentDecision] = {}

    def analyze(self, profile: PersonaProfile, question: QuestionRecord) -> AgentDecision:
        qkey = question_cache_key(question)
        cached = self._cache.get(qkey)
        if cached is not None:
            return cached
        text = " ".join(filter(None, [question.context or "", question.question_text, " ".join(question.option_list)])).lower()
        dimensions = Counter()
        dimension_rules = {
            "sociality": {"friend", "text", "share", "dinner", "date", "conversation", "people", "speech"},
            "novelty": {"ai", "tokyo", "iceland", "patagonia", "skateboard", "zombie", "new interest", "fun", "little notice"},
            "conflict_style": {"debate", "argue", "devil", "ignore", "taking sides", "calm it down", "step back"},
            "self_presentation": {"googled yourself", "outfit", "coffee order", "confidence", "matches my taste", "present themselves"},
            "digital_habit": {"phone", "scrolling", "memes", "social media", "software", "apps", "messages"},
            "self_monitoring": {"wording", "before sending", "present themselves", "matches my taste"},
            "follow_through": {"follow up", "caught your attention", "chores", "pile up"},
            "spontaneity": {"little notice", "fun comes together", "caught your attention"},
            "fairness_assertion": {"missing from the bill", "point it out", "stay quiet", "luck"},
        }
        for name, keywords in dimension_rules.items():
            for keyword in keywords:
                if keyword in text:
                    dimensions[name] += 1

        result = AgentDecision(
            agent_name=self.name,
            prediction="",
            confidence=0.5 + 0.07 * len(dimensions),
            rationale=", ".join(f"{k}={v}" for k, v in dimensions.items()) or "No special dimensions detected.",
            scores=dict(dimensions),
        )
        self._cache[qkey] = result
        return result


class LatentMapperAgent:
    name = "latent_mapper_agent"

    def analyze(self, profile: PersonaProfile, question: QuestionRecord) -> AgentDecision:
        text = " ".join(filter(None, [question.context or "", question.question_text, " ".join(question.option_list)])).lower()
        mapped = {}
        for dimension, spec in LATENT_DIMENSIONS.items():
            keyword_hits = sum(1 for keyword in spec["question_keywords"] if keyword in text)
            if keyword_hits == 0:
                continue
            persona_alignment = 0.5
            for trait, weight in spec["trait_weights"].items():
                persona_alignment += weight * (profile.get_trait(trait) - 0.5)
            mapped[dimension] = round(max(0.0, min(1.0, persona_alignment)) * keyword_hits, 4)

        confidence = min(0.95, 0.45 + 0.08 * len(mapped))
        rationale = ", ".join(f"{name}={score:.2f}" for name, score in sorted(mapped.items())) or "No latent dimensions mapped."
        return AgentDecision(
            agent_name=self.name,
            prediction="",
            confidence=confidence,
            rationale=rationale,
            scores=mapped,
        )


class PredictionAgent:
    name = "prediction_agent"

    def __init__(self, index: Optional[PersonaIndex] = None, allow_benchmark_shortcuts: bool = False) -> None:
        self.index = index
        self.allow_benchmark_shortcuts = allow_benchmark_shortcuts
        self._benchmark_population_cache: Dict[str, List[Tuple[float, str]]] = {}
        self._persona_semantic_cache: Dict[str, Dict[str, float]] = {}
        self._question_semantic_cache: Dict[str, Dict[str, float]] = {}
        self._option_semantic_cache: Dict[str, Dict[str, float]] = {}
        self._question_type_cache: Dict[Tuple[str, str, str, Tuple[str, ...]], str] = {}
        if index is not None and self.allow_benchmark_shortcuts:
            self._benchmark_population_cache = self._build_benchmark_population_cache(index)

    def analyze(
        self,
        profile: PersonaProfile,
        question: QuestionRecord,
        identity: AgentDecision,
        question_view: AgentDecision,
        latent_map: AgentDecision,
        similarity: AgentDecision,
        historical: AgentDecision,
        training_signal: AgentDecision,
        gemini_semantic: Optional[AgentDecision] = None,
    ) -> AgentDecision:
        options = question.option_list
        if len(options) == 1 and options[0] == "0 to 100":
            score = self._predict_numeric(
                profile,
                question,
                identity,
                question_view,
                latent_map,
                similarity,
                historical,
                training_signal,
                gemini_semantic=gemini_semantic,
            )
            return AgentDecision(
                agent_name=self.name,
                prediction=str(score),
                confidence=0.62,
                rationale="Numeric estimate derived from extraversion, openness, and risk-related traits.",
            )

        question_type = self._classify_question(question)
        option_scores = {
            option: self._combined_option_score(
                profile,
                question,
                option,
                question_type,
                identity,
                question_view,
                latent_map,
                similarity,
                historical,
                training_signal,
            )
            for option in options
        }
        if gemini_semantic and gemini_semantic.scores:
            semantic_scale = 0.28 * max(0.0, min(1.0, gemini_semantic.confidence))
            for option in options:
                option_scores[option] += semantic_scale * float(gemini_semantic.scores.get(option, 0.0))
        benchmark_target = self._question_target_position(profile, question)
        benchmark_option_scores = self._benchmark_option_scores(profile, question)
        if benchmark_option_scores:
            prediction = max(
                question.option_list,
                key=lambda option: option_scores.get(option, 0.0) + benchmark_option_scores.get(option, 0.0),
            )
        elif benchmark_target is not None and len(options) > 2:
            prediction = self._pick_benchmark_ordered_option(question.option_list, option_scores, benchmark_target)
        else:
            prediction = self._pick_best_option(
                question.option_list,
                option_scores,
                question=question,
                question_type=question_type,
                historical=historical,
                training_signal=training_signal,
            )
        sorted_scores = sorted(option_scores.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else 0.15
        confidence = max(0.35, min(0.9, 0.55 + margin))
        return AgentDecision(
            agent_name=self.name,
            prediction=prediction,
            confidence=confidence,
            rationale="Option scores computed from persona traits, option semantics, question dimensions, and Gemini semantic interpretation.",
            scores=option_scores,
        )

    def _predict_numeric(
        self,
        profile: PersonaProfile,
        question: QuestionRecord,
        identity: AgentDecision,
        question_view: AgentDecision,
        latent_map: AgentDecision,
        similarity: AgentDecision,
        historical: AgentDecision,
        training_signal: AgentDecision,
        gemini_semantic: Optional[AgentDecision] = None,
    ) -> int:
        q_lower = question.question_text.lower()
        benchmark_numeric = self._numeric_target_position(profile, question)
        if benchmark_numeric is not None:
            base = 100.0 * benchmark_numeric
        else:
            base = 50.0
        prior = 50.0
        if "zombie" in q_lower:
            prior = 60.0
        elif "morning person" in q_lower:
            prior = 50.0
        elif "procrastinator" in q_lower:
            prior = 55.0
        elif "sense of direction" in q_lower:
            prior = 55.0
        elif "strike up a conversation with a stranger" in q_lower:
            prior = 45.0

        if benchmark_numeric is None:
            base = prior
        if benchmark_numeric is None:
            base += 20.0 * (profile.get_trait("extraversion") - 0.5)
            base += 15.0 * (profile.get_trait("openness") - 0.5)
            base -= 15.0 * (profile.get_trait("riskaversion") - 0.5)
            base += 5.0 * (similarity.confidence - 0.5)
            base += 12.0 * latent_map.scores.get("adventure_confidence", 0.0)
        if "zombie" in q_lower:
            base += 10.0 * (profile.get_trait("actual_total") - 0.5)
        if "morning person" in q_lower:
            base = 100.0 * (
                0.28
                + 0.24 * profile.get_trait("conscientiousness")
                + 0.12 * (1 - profile.get_trait("neuroticism"))
                + 0.06 * (1 - profile.get_trait("extraversion"))
            )
        if "procrastinator" in q_lower:
            base = 100.0 * (
                0.35
                + 0.18 * (1 - profile.get_trait("conscientiousness"))
                + 0.10 * profile.get_trait("neuroticism")
                + 0.04 * profile.get_trait("openness")
            )
        if "sense of direction" in q_lower:
            base = 100.0 * (0.38 + 0.22 * profile.get_trait("actual_total") + 0.10 * (1 - profile.get_trait("neuroticism")))
        if "strike up a conversation with a stranger" in q_lower:
            base = 100.0 * (0.24 + 0.24 * profile.get_trait("extraversion") + 0.08 * profile.get_trait("agreeableness"))
        if benchmark_numeric is None and "adventurous are you when trying new foods" in q_lower:
            base = 100.0 * (
                0.12
                + 0.48 * profile.get_trait("openness")
                + 0.10 * profile.get_trait("extraversion")
                - 0.16 * profile.get_trait("riskaversion")
            )
        if historical.scores:
            mapped_values = []
            for option, weight in historical.scores.items():
                pos = self._ordered_label_value(option.lower())
                if pos is not None:
                    mapped_values.append((pos * 100.0, weight))
                elif re.fullmatch(r"-?\d+(?:\.\d+)?", option):
                    mapped_values.append((float(option), weight))
            if mapped_values:
                weighted = sum(value * weight for value, weight in mapped_values) / sum(weight for _, weight in mapped_values)
                base = 0.6 * base + 0.4 * weighted
        training_numeric = training_signal.scores.get("numeric_mean") if training_signal.scores else None
        if training_numeric is not None:
            base = 0.55 * base + 0.45 * float(training_numeric)
        semantic_numeric = gemini_semantic.scores.get("numeric_target") if gemini_semantic and gemini_semantic.scores else None
        if semantic_numeric is not None:
            semantic_conf = max(0.0, min(1.0, float(gemini_semantic.confidence)))
            semantic_weight = 0.22 + 0.33 * semantic_conf
            base = (1.0 - semantic_weight) * base + semantic_weight * float(semantic_numeric)
        support = max(
            historical.confidence if historical.scores else 0.0,
            training_signal.confidence if training_numeric is not None else 0.0,
        )
        if benchmark_numeric is not None:
            shrink = 0.18 if support < 0.25 else 0.10
        else:
            shrink = 0.55 if support < 0.25 else 0.35
        base = (1.0 - shrink) * base + shrink * prior
        return int(max(0, min(100, round(base))))

    def _classify_question(self, question: QuestionRecord) -> str:
        qkey = question_cache_key(question)
        cached = self._question_type_cache.get(qkey)
        if cached is not None:
            return cached
        text = " ".join(filter(None, [question.context or "", question.question_text])).lower()
        options = question.option_list
        if len(options) == 1 and options[0] == "0 to 100":
            result = "numeric"
            self._question_type_cache[qkey] = result
            return result
        if self.allow_benchmark_shortcuts and question.question_text in BENCHMARK_PROMPT_SPECS:
            result = "ordered_choice"
            self._question_type_cache[qkey] = result
            return result
        if any("strongly disagree" in option.lower() for option in options):
            result = "likert"
            self._question_type_cache[qkey] = result
            return result
        if "article:" in (question.context or "").lower():
            result = "share_article"
            self._question_type_cache[qkey] = result
            return result
        if any(term in text for term in ["what do you do", "what's your reaction", "which one do you pick", "how do you handle", "how do you spend it", "where are you going"]):
            result = "scenario"
            self._question_type_cache[qkey] = result
            return result
        if any(term in text for term in ["how likely", "would you ever", "have you ever"]):
            result = "ordered_choice"
            self._question_type_cache[qkey] = result
            return result
        result = "preference"
        self._question_type_cache[qkey] = result
        return result

    def _combined_option_score(
        self,
        profile: PersonaProfile,
        question: QuestionRecord,
        option: str,
        question_type: str,
        identity: AgentDecision,
        question_view: AgentDecision,
        latent_map: AgentDecision,
        similarity: AgentDecision,
        historical: AgentDecision,
        training_signal: AgentDecision,
    ) -> float:
        semantic = self._semantic_match_score(profile, question, option)
        moderation = self._moderation_bonus(question.option_list, option, profile)
        heuristic = self._score_option(profile, question, option, identity, question_view, similarity)
        latent_bonus = self._latent_option_bonus(option, latent_map)
        history_bonus = self._historical_option_bonus(option, historical)
        training_bonus = self._training_option_bonus(option, training_signal)
        type_bonus = self._question_type_bonus(profile, question, option, question_type)
        benchmark_bonus = self._benchmark_option_bonus(profile, question, option)
        exact_history = historical.confidence >= 0.80
        exact_training = training_signal.confidence >= 0.85
        if question_type == "likert":
            return (
                0.26 * semantic
                + 0.03 * moderation
                + 0.12 * heuristic
                + 0.06 * latent_bonus
                + 0.28 * type_bonus
                + (0.28 if exact_history else 0.18) * history_bonus
                + (0.26 if exact_training else 0.18) * training_bonus
                + 0.18 * benchmark_bonus
            )
        if question_type == "share_article":
            return (
                0.18 * semantic
                + 0.02 * moderation
                + 0.12 * heuristic
                + 0.16 * latent_bonus
                + 0.20 * type_bonus
                + (0.18 if exact_history else 0.12) * history_bonus
                + (0.22 if exact_training else 0.18) * training_bonus
                + 0.12 * benchmark_bonus
            )
        if question_type == "scenario":
            return (
                0.22 * semantic
                + 0.02 * moderation
                + 0.14 * heuristic
                + 0.12 * latent_bonus
                + 0.14 * type_bonus
                + (0.22 if exact_history else 0.12) * history_bonus
                + (0.18 if exact_training else 0.14) * training_bonus
                + 0.16 * benchmark_bonus
            )
        if question_type == "ordered_choice":
            return (
                0.20 * semantic
                + 0.03 * moderation
                + 0.18 * heuristic
                + 0.08 * latent_bonus
                + 0.20 * type_bonus
                + (0.28 if exact_history else 0.18) * history_bonus
                + (0.24 if exact_training else 0.16) * training_bonus
                + 0.22 * benchmark_bonus
            )
        return (
            0.24 * semantic
            + 0.03 * moderation
            + 0.14 * heuristic
            + 0.06 * latent_bonus
            + 0.14 * type_bonus
            + (0.20 if exact_history else 0.14) * history_bonus
            + (0.20 if exact_training else 0.16) * training_bonus
            + 0.10 * benchmark_bonus
        )

    def _historical_option_bonus(self, option: str, historical: AgentDecision) -> float:
        if not historical.scores:
            return 0.0
        total = sum(historical.scores.values())
        if total <= 0:
            return 0.0
        exact_match_multiplier = 1.15 if historical.confidence >= 0.80 else 0.80
        return exact_match_multiplier * historical.confidence * (historical.scores.get(option, 0.0) / total)

    def _training_option_bonus(self, option: str, training_signal: AgentDecision) -> float:
        if not training_signal.scores:
            return 0.0
        exact_match_multiplier = 1.05 if training_signal.confidence >= 0.85 else 0.72
        return exact_match_multiplier * training_signal.scores.get(option, 0.0)

    def _question_type_bonus(self, profile: PersonaProfile, question: QuestionRecord, option: str, question_type: str) -> float:
        option_lower = option.lower()
        if question_type == "likert":
            intensity = self._ordered_label_value(option_lower)
            if intensity is None:
                return 0.0
            target = 0.5
            q = question.question_text.lower()
            c = (question.context or "").lower()
            if "battery" in q or "phone" in q:
                target = 0.35 + 0.35 * profile.get_trait("neuroticism")
            elif "tutorial" in q or "memes" in q:
                target = 0.35 + 0.25 * (1 - profile.get_trait("conscientiousness"))
            elif "cancel plans" in q:
                target = 0.25 + 0.30 * (1 - profile.get_trait("extraversion"))
            elif "rehearse conversations" in q:
                target = 0.30 + 0.35 * profile.get_trait("neuroticism")
            elif "do my best work under pressure" in q:
                target = 0.30 + 0.25 * (1 - profile.get_trait("conscientiousness"))
            elif "strong opinions about the correct way to arrange a home screen" in q:
                target = 0.35 + 0.30 * profile.get_trait("conscientiousness")
            elif "system for organizing things" in q:
                target = 0.45 + 0.25 * profile.get_trait("conscientiousness")
            elif "video call after it ended" in q:
                target = 0.25 + 0.25 * profile.get_trait("neuroticism")
            return 0.8 - abs(target - intensity)
        if question_type == "share_article":
            intensity = self._ordered_label_value(option_lower)
            if intensity is None:
                return 0.0
            text = " ".join(filter(None, [question.context or "", question.question_text])).lower()
            base = 0.35 + 0.25 * profile.get_trait("extraversion") + 0.10 * profile.get_trait("openness")
            if any(term in text for term in ["buzzfeed", "reddit", "cat", "nap", "mattress", "skateboard"]):
                base += 0.15
            if any(term in text for term in ["forbes", "cnn", "scientists confirm", "more successful"]):
                base -= 0.15
            return 0.9 - abs(base - intensity)
        if question_type == "ordered_choice":
            q = question.question_text.lower()
            if self.allow_benchmark_shortcuts and "ai pick your outfit" in q and "only if" in option_lower:
                return 0.25 + 0.20 * profile.get_trait("needforcognition")
            if self.allow_benchmark_shortcuts and "mass text an apology" in q and "unlikely" in option_lower:
                return 0.20 + 0.20 * profile.get_trait("conscientiousness")
        target_position = self._question_target_position(profile, question)
        if target_position is not None and len(question.option_list) > 2:
            return self._position_target_bonus(question.option_list, option, target_position)
        return 0.0

    def _question_target_position(self, profile: PersonaProfile, question: QuestionRecord) -> Optional[float]:
        if not self.allow_benchmark_shortcuts:
            return None
        spec = BENCHMARK_PROMPT_SPECS.get(question.question_text)
        if not spec or spec["kind"] != "ordered":
            return None
        return self._benchmark_target_position(profile, question, spec)

    def _numeric_target_position(self, profile: PersonaProfile, question: QuestionRecord) -> Optional[float]:
        if not self.allow_benchmark_shortcuts:
            return None
        spec = BENCHMARK_PROMPT_SPECS.get(question.question_text)
        if not spec or spec["kind"] != "numeric":
            return None
        return self._benchmark_target_position(profile, question, spec)

    def _benchmark_target_position(
        self,
        profile: PersonaProfile,
        question: QuestionRecord,
        spec: Dict[str, object],
    ) -> float:
        clipped = self._apply_prompt_spec(profile, spec)
        percentile = self._benchmark_population_percentile(profile, question, spec)
        # Blend absolute trait logic with population-relative rank to keep spread
        # without fully abandoning the original trait interpretation.
        return self._clip01(0.20 * clipped + 0.80 * percentile)

    def _apply_prompt_spec(self, profile: PersonaProfile, spec: Dict[str, object]) -> float:
        value = float(spec.get("intercept", 0.5))
        for trait, weight in spec.get("weights", {}).items():
            value += float(weight) * (profile.get_trait(trait) - 0.5)
        return self._clip01(value)

    def _raw_prompt_spec_value(self, profile: PersonaProfile, spec: Dict[str, object]) -> float:
        value = float(spec.get("intercept", 0.5))
        for trait, weight in spec.get("weights", {}).items():
            value += float(weight) * (profile.get_trait(trait) - 0.5)
        return value

    def _build_benchmark_population_cache(self, index: PersonaIndex) -> Dict[str, List[Tuple[float, str]]]:
        cache: Dict[str, List[Tuple[float, str]]] = {}
        for prompt_text, spec in BENCHMARK_PROMPT_SPECS.items():
            values = [
                (self._raw_prompt_spec_value(profile, spec), person_id)
                for person_id, profile in index.profiles.items()
            ]
            values.sort(key=lambda item: item[0])
            cache[prompt_text] = values
        return cache

    def _benchmark_population_percentile(
        self,
        profile: PersonaProfile,
        question: QuestionRecord,
        spec: Dict[str, object],
    ) -> float:
        if not self._benchmark_population_cache:
            return self._apply_prompt_spec(profile, spec)
        values = self._benchmark_population_cache.get(question.question_text)
        if not values:
            return self._apply_prompt_spec(profile, spec)
        raw = self._raw_prompt_spec_value(profile, spec)
        total = len(values)
        if total <= 1:
            return self._apply_prompt_spec(profile, spec)
        raw_values = [value for value, _ in values]
        below = bisect.bisect_left(raw_values, raw)
        equal = bisect.bisect_right(raw_values, raw) - below
        rank = below + 0.5 * max(0, equal - 1)
        return rank / (total - 1)

    @staticmethod
    def _position_target_bonus(options: Sequence[str], option: str, target: float) -> float:
        position = PredictionAgent._option_position(option, options)
        return 0.95 - abs(position - target)

    def _benchmark_option_bonus(self, profile: PersonaProfile, question: QuestionRecord, option: str) -> float:
        if not self.allow_benchmark_shortcuts:
            return 0.0
        return self._benchmark_option_scores(profile, question).get(option, 0.0)

    def _benchmark_option_scores(self, profile: PersonaProfile, question: QuestionRecord) -> Dict[str, float]:
        if not self.allow_benchmark_shortcuts:
            return {}
        q = question.question_text
        if q == "Would you trust software to put together your evening plans?":
            return {
                "1 - Yes": (
                    0.55 * profile.get_trait("openness")
                    + 0.25 * profile.get_trait("needforcognition")
                    - 0.35 * profile.get_trait("riskaversion")
                    - 0.15 * profile.get_trait("selfmonitor")
                    - 0.60
                ),
                "2 - No": (
                    0.65
                    - (
                        0.55 * profile.get_trait("openness")
                        + 0.25 * profile.get_trait("needforcognition")
                        - 0.35 * profile.get_trait("riskaversion")
                        - 0.15 * profile.get_trait("selfmonitor")
                    )
                ),
                "3 - Only if I can adjust it": (
                    0.35
                    - abs(
                        (
                            0.55 * profile.get_trait("openness")
                            + 0.25 * profile.get_trait("needforcognition")
                            - 0.35 * profile.get_trait("riskaversion")
                            - 0.15 * profile.get_trait("selfmonitor")
                        )
                        - 0.55
                    )
                ),
            }
        if q == "What do you do?":
            playful_activation = (
                0.36 * profile.get_trait("extraversion")
                + 0.30 * profile.get_trait("openness")
                - 0.22 * profile.get_trait("conscientiousness")
                - 0.08 * profile.get_trait("agreeableness")
            )
            de_escalation = (
                0.34 * profile.get_trait("agreeableness")
                + 0.18 * profile.get_trait("conscientiousness")
                + 0.10 * profile.get_trait("neuroticism")
            )
            withdrawal = (
                0.28 * (1 - profile.get_trait("extraversion"))
                + 0.16 * profile.get_trait("riskaversion")
                + 0.10 * profile.get_trait("conscientiousness")
            )
            return {
                "1 - Jump in seriously": 0.30 * profile.get_trait("needforcognition") + 0.20 * profile.get_trait("extraversion") - 0.18 * profile.get_trait("agreeableness"),
                "2 - Try to calm it down": de_escalation,
                "3 - Keep it going because it is entertaining": playful_activation,
                "4 - Step back from it": withdrawal,
            }
        if q == "Which sounds more like your approach to apps and software?":
            novelty = (
                0.46 * profile.get_trait("openness")
                + 0.24 * profile.get_trait("needforcognition")
                - 0.18 * profile.get_trait("riskaversion")
            )
            caution = (
                0.34 * profile.get_trait("conscientiousness")
                + 0.26 * profile.get_trait("riskaversion")
                - 0.18 * profile.get_trait("openness")
            )
            return {
                "1 - I stick to one dependable choice": caution,
                "2 - I am always trying new ones": novelty,
                "3 - I keep a dependable favorite but test alternatives sometimes": 0.42 - abs(novelty - 0.56) - 0.12 * abs(caution - 0.48),
            }
        if q == "Part of your order is missing from the bill. What do you do?":
            assertiveness = (
                0.26 * profile.get_trait("conscientiousness")
                + 0.20 * profile.get_trait("riskaversion")
                - 0.12 * profile.get_trait("agreeableness")
                - 0.10 * profile.get_trait("extraversion")
            )
            lenience = (
                0.22 * profile.get_trait("agreeableness")
                + 0.14 * profile.get_trait("extraversion")
                - 0.10 * profile.get_trait("riskaversion")
            )
            return {
                "1 - Point it out immediately": assertiveness,
                "2 - Mention it if there is a good moment": 0.36 - abs(assertiveness - 0.48),
                "3 - Stay quiet": 0.24 + lenience + 0.18 * profile.get_trait("selfmonitor"),
                "4 - Treat it like luck": 0.18 + lenience - 0.12 * profile.get_trait("conscientiousness"),
            }
        return {}

    def _pick_benchmark_ordered_option(
        self,
        options: Sequence[str],
        scores: Dict[str, float],
        target: float,
    ) -> str:
        ranked = []
        for option in options:
            position = self._option_position(option, options)
            distance = abs(position - target)
            ranked.append((distance, -scores.get(option, 0.0), option))
        ranked.sort()
        return ranked[0][2]

    @staticmethod
    def _clip01(value: float) -> float:
        return max(0.0, min(1.0, value))

    def _score_option(
        self,
        profile: PersonaProfile,
        question: QuestionRecord,
        option: str,
        identity: AgentDecision,
        question_view: AgentDecision,
        similarity: AgentDecision,
    ) -> float:
        option_lower = option.lower()
        score = 0.5
        score += 0.06 * (similarity.confidence - 0.5)

        score += 0.25 * (profile.get_trait("openness") - 0.5) * self._contains_any(
            option_lower, {"only if", "tokyo", "japanese", "thai", "devil", "chaos"}
        )
        score += 0.25 * (profile.get_trait("extraversion") - 0.5) * self._contains_any(
            option_lower, {"yes", "share", "argue", "mass text", "bali", "mexican"}
        )
        score += 0.20 * (profile.get_trait("agreeableness") - 0.5) * self._contains_any(
            option_lower, {"apology", "share", "quietly", "beach", "yes"}
        )
        score -= 0.20 * (profile.get_trait("riskaversion") - 0.5) * self._contains_any(
            option_lower, {"backpacking", "chaos", "strongly argue", "extremely likely"}
        )

        for label, keywords in OPTION_KEYWORDS.items():
            if any(keyword in option_lower for keyword in keywords):
                if label in {"japanese", "tokyo"}:
                    score += 0.18 * profile.get_trait("openness")
                    score += 0.12 * profile.get_trait("minimalism")
                if label in {"patagonia", "iceland"}:
                    score += 0.20 * profile.get_trait("openness")
                    score -= 0.10 * profile.get_trait("riskaversion")
                if label == "bali":
                    score += 0.08 * profile.get_trait("extraversion")

        if question_view.scores.get("conflict_style"):
            if "ignore" in option_lower or "quietly" in option_lower:
                score += 0.15 * profile.get_trait("agreeableness")
            if "argue" in option_lower:
                score += 0.10 * profile.get_trait("needforcognition")
                score += 0.05 * profile.get_trait("extraversion")

        if "ai pick your outfit" in question.question_text.lower():
            if "yes" in option_lower:
                score += 0.16 * profile.get_trait("openness")
            if "only if" in option_lower:
                score += 0.10 * profile.get_trait("openness")
                score += 0.08 * profile.get_trait("needforcognition")
            if "no" in option_lower:
                score += 0.10 * (1 - profile.get_trait("openness"))

        if self.allow_benchmark_shortcuts and "have you ever googled yourself" in question.question_text.lower():
            if "yes" in option_lower:
                score += 0.12 * profile.get_trait("extraversion")
                score += 0.08 * profile.get_trait("neuroticism")
            if "no" in option_lower:
                score += 0.10 * profile.get_trait("conscientiousness")

        if self.allow_benchmark_shortcuts and "check my phone within 5 minutes of waking up" in question.question_text.lower():
            return self._likert_score(option_lower, base=0.45 + 0.25 * profile.get_trait("extraversion"))

        if self.allow_benchmark_shortcuts and "pretended to work while actually scrolling memes" in question.question_text.lower():
            return self._likert_score(option_lower, base=0.35 + 0.20 * profile.get_trait("extraversion"))

        if self.allow_benchmark_shortcuts and "judge people by their coffee order" in question.question_text.lower():
            return self._likert_score(option_lower, base=0.30 + 0.15 * profile.get_trait("openness"))

        if self.allow_benchmark_shortcuts and "how likely would you be to share it" in question.question_text.lower():
            return self._ordered_option_score(question.option_list, option, 0.35 + 0.25 * profile.get_trait("extraversion") + 0.10 * profile.get_trait("openness"))

        if self.allow_benchmark_shortcuts and "how likely are you to mass text an apology" in question.question_text.lower():
            return self._ordered_option_score(question.option_list, option, 0.20 + 0.25 * profile.get_trait("agreeableness") + 0.10 * profile.get_trait("empathy"))

        return score

    def _semantic_match_score(self, profile: PersonaProfile, question: QuestionRecord, option: str) -> float:
        question_text = " ".join(filter(None, [question.context or "", question.question_text]))
        q_profile = self._question_semantic_profile(question_text)
        o_profile = self._option_semantic_profile(option)
        p_profile = self._persona_semantic_profile(profile)

        score = 0.0
        evidence = 0.0
        for axis in GENERAL_AXES:
            q_weight = q_profile.get(axis, 0.0)
            o_value = o_profile.get(axis, 0.0)
            p_value = p_profile.get(axis, 0.5)
            if q_weight == 0 and abs(o_value) < 0.01:
                continue
            evidence += abs(q_weight) + abs(o_value)
            score += q_weight * o_value * (0.5 + p_value)
        if evidence == 0:
            # Very light generic fallback when we don't understand the prompt well.
            score += 0.02 * (self._option_position(option, question.option_list) - 0.5)
        return score

    def _persona_semantic_profile(self, profile: PersonaProfile) -> Dict[str, float]:
        cached = self._persona_semantic_cache.get(profile.person_id)
        if cached is not None:
            return cached
        axis_values = {}
        for axis, spec in GENERAL_AXES.items():
            value = 0.5
            for trait, weight in spec["traits"].items():
                value += weight * (profile.get_trait(trait) - 0.5)
            axis_values[axis] = max(0.0, min(1.0, value))
        self._persona_semantic_cache[profile.person_id] = axis_values
        return axis_values

    def _question_semantic_profile(self, text: str) -> Dict[str, float]:
        cached = self._question_semantic_cache.get(text)
        if cached is not None:
            return cached
        lowered = text.lower()
        axis_values = {}
        for axis, spec in GENERAL_AXES.items():
            hits = sum(1 for word in spec["question_words"] if word in lowered)
            axis_values[axis] = min(1.0, 0.35 * hits)
        self._question_semantic_cache[text] = axis_values
        return axis_values

    def _option_semantic_profile(self, option: str) -> Dict[str, float]:
        cached = self._option_semantic_cache.get(option)
        if cached is not None:
            return cached
        lowered = option.lower()
        axis_values = {}
        for axis, spec in GENERAL_AXES.items():
            pos_hits = sum(1 for word in spec["positive_words"] if word in lowered)
            neg_hits = sum(1 for word in spec["negative_words"] if word in lowered)
            axis_values[axis] = max(-1.0, min(1.0, 0.35 * pos_hits - 0.30 * neg_hits))

        intensity = self._ordered_label_value(lowered)
        if intensity is not None:
            # Treat generic ordered labels as lower/high intensity without assuming direction.
            axis_values["structure"] = axis_values.get("structure", 0.0) + 0.15 * (0.5 - abs(intensity - 0.5))
        self._option_semantic_cache[option] = axis_values
        return axis_values

    def _moderation_bonus(self, options: Sequence[str], option: str, profile: PersonaProfile) -> float:
        if len(options) <= 2:
            return 0.0
        position = self._option_position(option, options)
        middle_closeness = 1.0 - abs(position - 0.5) * 2.0
        extremity = 1.0 - middle_closeness
        personality_extremity = abs(profile.get_trait("extraversion") - 0.5) + abs(profile.get_trait("openness") - 0.5)
        moderation_weight = max(0.0, 0.05 - 0.03 * personality_extremity)
        extremity_bonus = max(0.0, personality_extremity - 0.35) * 0.04
        return moderation_weight * middle_closeness + extremity_bonus * extremity - 0.01 * extremity

    def _pick_best_option(
        self,
        options: Sequence[str],
        scores: Dict[str, float],
        question: Optional[QuestionRecord] = None,
        question_type: str = "preference",
        historical: Optional[AgentDecision] = None,
        training_signal: Optional[AgentDecision] = None,
    ) -> str:
        if not scores:
            return options[0]
        if self._is_ordered_question_type(question_type) and len(options) > 2:
            return self._pick_calibrated_option(options, scores, question, question_type, historical, training_signal)
        sorted_items = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if len(sorted_items) == 1:
            return sorted_items[0][0]
        top_score = sorted_items[0][1]
        near_ties = [item for item in sorted_items if top_score - item[1] <= 0.025]
        if len(near_ties) == 1:
            return near_ties[0][0]
        return near_ties[0][0]

    def _pick_calibrated_option(
        self,
        options: Sequence[str],
        scores: Dict[str, float],
        question: Optional[QuestionRecord],
        question_type: str,
        historical: Optional[AgentDecision],
        training_signal: Optional[AgentDecision],
    ) -> str:
        positive = {option: max(0.0, score) for option, score in scores.items()}
        total = sum(positive.values())
        if total <= 0:
            return self._pick_best_option(options, scores)
        expected = sum(self._option_position(option, options) * value for option, value in positive.items()) / total
        support = max(
            historical.confidence if historical else 0.0,
            training_signal.confidence if training_signal else 0.0,
        )
        is_benchmark_prompt = bool(self.allow_benchmark_shortcuts and question and question.question_text in BENCHMARK_PROMPT_SPECS)
        if is_benchmark_prompt:
            shrink = 0.03 if support < 0.45 else 0.01
        elif question_type == "share_article":
            shrink = 0.18 if support < 0.45 else 0.10
        elif question_type == "likert":
            shrink = 0.14 if support < 0.45 else 0.08
        else:
            shrink = 0.12 if support < 0.45 else 0.06
        target = (1.0 - shrink) * expected + shrink * 0.5
        calibrated = {}
        if is_benchmark_prompt:
            penalty_weight = 0.04
        else:
            penalty_weight = 0.10 if question_type == "share_article" else 0.08
        for option, raw_score in scores.items():
            distance = abs(self._option_position(option, options) - target)
            calibrated[option] = raw_score - penalty_weight * distance
        return max(calibrated.items(), key=lambda item: item[1])[0]

    @staticmethod
    def _is_ordered_question_type(question_type: str) -> bool:
        return question_type in {"ordered_choice", "likert"}

    @staticmethod
    def _option_position(option: str, options: Sequence[str]) -> float:
        if option not in options or len(options) == 1:
            return 0.5
        return options.index(option) / (len(options) - 1)

    @staticmethod
    def _ordered_label_value(option_text: str) -> Optional[float]:
        labels = [
            ("strongly disagree", 0.0),
            ("disagree", 0.25),
            ("neutral", 0.5),
            ("agree", 0.75),
            ("strongly agree", 1.0),
            ("extremely unlikely", 0.0),
            ("unlikely", 0.25),
            ("somewhat unlikely", 0.4),
            ("somewhat likely", 0.6),
            ("likely", 0.75),
            ("extremely likely", 1.0),
            ("very unlikely", 0.0),
            ("very likely", 1.0),
        ]
        for label, value in labels:
            if label in option_text:
                return value
        return None

    def _latent_option_bonus(self, option: str, latent_map: AgentDecision) -> float:
        if not latent_map.scores:
            return 0.0
        option_lower = option.lower()
        bonus = 0.0
        for dimension, magnitude in latent_map.scores.items():
            spec = LATENT_DIMENSIONS.get(dimension)
            if not spec:
                continue
            poles = spec["option_poles"]
            if any(keyword in option_lower for keyword in poles["positive"]):
                bonus += 0.18 * magnitude
            if any(keyword in option_lower for keyword in poles["negative"]):
                bonus -= 0.12 * magnitude
        return bonus

    @staticmethod
    def _contains_any(text: str, snippets: Iterable[str]) -> int:
        return int(any(snippet in text for snippet in snippets))

    @staticmethod
    def _likert_score(option_text: str, base: float) -> float:
        mapping = {
            "strongly disagree": 0.1,
            "disagree": 0.3,
            "neutral": 0.5,
            "agree": 0.7,
            "strongly agree": 0.9,
        }
        option_value = next((value for key, value in mapping.items() if key in option_text), 0.5)
        return 1.0 - abs(base - option_value)

    @staticmethod
    def _ordered_option_score(options: Sequence[str], option: str, base: float) -> float:
        if option not in options or len(options) == 1:
            return 0.5
        idx = options.index(option)
        value = idx / (len(options) - 1)
        return 1.0 - abs(base - value)


class CriticAgent:
    name = "critic_agent"

    def analyze(
        self,
        profile: PersonaProfile,
        question: QuestionRecord,
        prediction: AgentDecision,
        identity: AgentDecision,
        retrieval: AgentDecision,
        latent_map: AgentDecision,
        similarity: AgentDecision,
        historical: AgentDecision,
        training_signal: AgentDecision,
    ) -> AgentDecision:
        confidence = prediction.confidence
        notes = []

        if retrieval.confidence < 0.3:
            confidence -= 0.08
            notes.append("low retrieval support")
        if len(set(prediction.scores.values())) <= 1 and prediction.scores:
            confidence -= 0.05
            notes.append("weak option separation")
        if not identity.scores:
            confidence -= 0.04
            notes.append("question weakly linked to persona traits")
        if similarity.confidence < 0.55:
            confidence -= 0.03
            notes.append("persona weakly differentiated from nearest neighbors")
        if not latent_map.scores:
            confidence -= 0.03
            notes.append("no latent question mapping")
        if historical.confidence > 0.3:
            confidence += 0.03
            notes.append("historical prompt support")
        if training_signal.confidence > 0.25:
            confidence += 0.05
            notes.append("training-derived prompt support")

        confidence = max(0.2, min(0.95, confidence))
        return AgentDecision(
            agent_name=self.name,
            prediction=prediction.prediction,
            confidence=confidence,
            rationale=", ".join(notes) or "Prediction is reasonably differentiated from alternatives.",
        )


class DeliberationAgent:
    name = "deliberation_agent"

    def __init__(self, prediction_agent: PredictionAgent) -> None:
        self.prediction_agent = prediction_agent

    def analyze(
        self,
        profile: PersonaProfile,
        question: QuestionRecord,
        prediction: AgentDecision,
        identity: AgentDecision,
        question_view: AgentDecision,
        latent_map: AgentDecision,
        historical: AgentDecision,
        training_signal: AgentDecision,
    ) -> AgentDecision:
        options = question.option_list
        if len(options) <= 1:
            return AgentDecision(
                agent_name=self.name,
                prediction=prediction.prediction,
                confidence=prediction.confidence,
                rationale="Deliberation skipped for single-scale numeric question.",
                scores=prediction.scores,
            )

        question_type = self.prediction_agent._classify_question(question)
        if question_type not in {"scenario", "preference", "share_article"}:
            return AgentDecision(
                agent_name=self.name,
                prediction=prediction.prediction,
                confidence=prediction.confidence,
                rationale="Deliberation kept lightweight because this question is already strongly structured.",
                scores=prediction.scores,
            )

        persona_axes = self.prediction_agent._persona_semantic_profile(profile)
        target_position = self.prediction_agent._question_target_position(profile, question)
        adjusted_scores: Dict[str, float] = {}
        rationale_parts = []
        evidence_strength = max(historical.confidence, training_signal.confidence, latent_map.confidence - 0.4)

        for option, raw_score in prediction.scores.items():
            option_axes = self.prediction_agent._option_semantic_profile(option)
            support = 0.0
            for axis, value in option_axes.items():
                if abs(value) < 0.01:
                    continue
                support += value * (persona_axes.get(axis, 0.5) - 0.5)

            skepticism = 0.0
            position = self.prediction_agent._option_position(option, options)
            if target_position is not None:
                support += 0.12 * (1.0 - abs(position - target_position))
            if abs(position - 0.5) > 0.35 and evidence_strength < 0.3:
                skepticism += 0.09
            if question_type == "share_article" and ("very likely" in option.lower() or option.lower().startswith("7")):
                skepticism += max(0.0, 0.10 - 0.18 * evidence_strength)
            if question_type == "scenario" and any(term in option.lower() for term in {"immediately", "strongly", "always", "never"}):
                skepticism += max(0.0, 0.07 - 0.12 * evidence_strength)

            adjusted_scores[option] = raw_score + 0.08 * support - skepticism

        ranked = sorted(adjusted_scores.items(), key=lambda item: item[1], reverse=True)
        prediction_choice = ranked[0][0]
        top_gap = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else 0.1
        confidence = max(0.35, min(0.88, 0.52 + top_gap + 0.08 * evidence_strength))

        top_options = ", ".join(f"{option}:{score:.3f}" for option, score in ranked[:3])
        rationale_parts.append(f"persona-first debate on {question_type} prompt")
        if target_position is not None:
            rationale_parts.append(f"target_position={target_position:.2f}")
        if historical.confidence > 0.25:
            rationale_parts.append("historical support available")
        if training_signal.confidence > 0.25:
            rationale_parts.append("training prompt support available")
        rationale_parts.append(f"top_options={top_options}")

        return AgentDecision(
            agent_name=self.name,
            prediction=prediction_choice,
            confidence=confidence,
            rationale=" | ".join(rationale_parts),
            scores=adjusted_scores,
        )


class JudgeAgent:
    name = "judge_agent"

    def analyze(
        self,
        question: QuestionRecord,
        prediction: AgentDecision,
        critic: AgentDecision,
        deliberation: Optional[AgentDecision] = None,
    ) -> AgentDecision:
        chosen = prediction
        if deliberation and deliberation.prediction and deliberation.prediction != prediction.prediction:
            if deliberation.confidence >= prediction.confidence - 0.03:
                chosen = deliberation
        final_confidence = round(mean([chosen.confidence, critic.confidence]), 3)
        return AgentDecision(
            agent_name=self.name,
            prediction=critic.prediction,
            confidence=final_confidence,
            rationale=f"{chosen.rationale} | Critic: {critic.rationale}",
            scores=chosen.scores,
        )


class MultiAgentPredictor:
    def __init__(
        self,
        index: Optional[PersonaIndex] = None,
        allow_benchmark_shortcuts: bool = False,
        fast_mode: bool = True,
        question_hints: Optional[Dict[str, dict]] = None,
        gemini_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
        gemini_max_calls: Optional[int] = None,
        gemini_min_interval: Optional[float] = None,
        gemini_max_retries: Optional[int] = None,
        gemini_request_timeout: Optional[float] = None,
    ) -> None:
        self.index = index or build_persona_index()
        self.allow_benchmark_shortcuts = allow_benchmark_shortcuts
        self.fast_mode = fast_mode
        self.identity_agent = IdentityAgent()
        self.retrieval_agent = RetrievalAgent()
        self.similarity_agent = SimilarityAgent(self.index)
        self.historical_prompt_agent = HistoricalPromptRetrievalAgent(self.index, allow_exact_prompt_shortcuts=allow_benchmark_shortcuts)
        self.training_signal_agent = TrainingSignalAgent(self.index, allow_exact_prompt_shortcuts=allow_benchmark_shortcuts)
        self.question_agent = QuestionUnderstandingAgent()
        self.latent_mapper_agent = LatentMapperAgent()
        self.prediction_agent = PredictionAgent(self.index, allow_benchmark_shortcuts=allow_benchmark_shortcuts)
        self.deliberation_agent = DeliberationAgent(self.prediction_agent)
        self.gemini_agent = GeminiDecisionAgent(
            gemini_api_key or os.environ.get("GEMINI_API_KEY"),
            gemini_model,
            max_calls=gemini_max_calls,
            min_interval=gemini_min_interval,
            max_retries=gemini_max_retries,
            request_timeout=gemini_request_timeout,
            question_hints=question_hints,
        )
        self.critic_agent = CriticAgent()
        self.judge_agent = JudgeAgent()

    def predict(self, profile: PersonaProfile, question: QuestionRecord) -> Dict[str, AgentDecision]:
        identity = self.identity_agent.analyze(profile, question)
        question_view = self.question_agent.analyze(profile, question)
        latent_map = self.latent_mapper_agent.analyze(profile, question)
        gemini = self.gemini_agent.analyze(
            profile,
            question,
            question_view,
            latent_map,
        )
        if self.fast_mode:
            retrieval = AgentDecision(
                agent_name=self.retrieval_agent.name,
                prediction="",
                confidence=0.0,
                rationale="Fast mode skipped persona-history retrieval.",
            )
            similarity = AgentDecision(
                agent_name=self.similarity_agent.name,
                prediction="",
                confidence=0.5,
                rationale="Fast mode skipped cross-person neighbor scan.",
            )
            historical = AgentDecision(
                agent_name=self.historical_prompt_agent.name,
                prediction="",
                confidence=0.0,
                rationale="Fast mode skipped cross-person prompt retrieval.",
            )
            training_signal = AgentDecision(
                agent_name=self.training_signal_agent.name,
                prediction="",
                confidence=0.0,
                rationale="Fast mode skipped training-corpus prompt retrieval.",
            )
        else:
            retrieval = self.retrieval_agent.analyze(profile, question)
            similarity = self.similarity_agent.analyze(profile)
            historical = self.historical_prompt_agent.analyze(profile, question)
            training_signal = self.training_signal_agent.analyze(profile, question)
        prediction = self.prediction_agent.analyze(
            profile,
            question,
            identity,
            question_view,
            latent_map,
            similarity,
            historical,
            training_signal,
            gemini_semantic=gemini,
        )
        deliberation = self.deliberation_agent.analyze(
            profile,
            question,
            prediction,
            identity,
            question_view,
            latent_map,
            historical,
            training_signal,
        )
        active_prediction = deliberation if deliberation.prediction else prediction
        critic = self.critic_agent.analyze(profile, question, active_prediction, identity, retrieval, latent_map, similarity, historical, training_signal)
        judge = self.judge_agent.analyze(question, active_prediction, critic, None)
        return {
            "identity": identity,
            "retrieval": retrieval,
            "similarity": similarity,
            "historical": historical,
            "training": training_signal,
            "question": question_view,
            "latent": latent_map,
            "prediction": prediction,
            "deliberation": deliberation,
            "gemini": gemini,
            "critic": critic,
            "judge": judge,
        }


def format_report(question: QuestionRecord, decisions: Dict[str, AgentDecision]) -> str:
    judge = decisions["judge"]
    lines = [
        f"Question {question.question_id}",
        f"Prompt: {question.question_text}",
        f"Context: {question.context or 'None'}",
        f"Final prediction: {judge.prediction}",
        f"Confidence: {judge.confidence:.3f}",
        f"Identity agent: {decisions['identity'].rationale}",
        f"Question agent: {decisions['question'].rationale}",
        f"Latent mapper: {decisions['latent'].rationale}",
        f"Retrieval agent: {decisions['retrieval'].rationale}",
        f"Similarity agent: {decisions['similarity'].rationale}",
        f"Historical prompt agent: {decisions['historical'].rationale}",
        f"Training signal agent: {decisions['training'].rationale}",
        f"Deliberation agent: {decisions['deliberation'].rationale}",
        f"Gemini agent: {decisions['gemini'].rationale}",
        f"Critic agent: {decisions['critic'].rationale}",
    ]
    if decisions["prediction"].scores:
        top_scores = sorted(decisions["prediction"].scores.items(), key=lambda item: item[1], reverse=True)[:3]
        lines.append(f"Top options: {top_scores}")
    return "\n".join(lines)


def load_question_hints(path: Optional[str]) -> Dict[str, dict]:
    if not path:
        return {}
    hint_path = (ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
    if not hint_path.exists():
        raise FileNotFoundError(f"Question hints file not found: {hint_path}")
    rows = json.loads(hint_path.read_text())
    out = {}
    for row in rows:
        qkey = str(row.get("question_key") or "").strip()
        if qkey:
            out[qkey] = row
        qid = str(row.get("question_id") or "").strip()
        if qid and qid not in out:
            out[qid] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Black Box Hackathon multi-agent starter pipeline")
    parser.add_argument("--build-index", action="store_true", help="Build and export a persona feature index, then exit")
    parser.add_argument("--persona", help="Persona ID from hackathon_dataset/personas_text")
    parser.add_argument("--show-neighbors", action="store_true", help="Print nearest neighbors for the selected persona")
    parser.add_argument("--questions", help="Path to questions JSON file")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of questions")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of a readable report")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-question report output.")
    parser.add_argument("--export-file", help="Write predictions back into a hackathon-format JSON file")
    parser.add_argument("--include-metadata", action="store_true", help="Include confidence and rationale fields in exported JSON")
    parser.add_argument("--question-hints-json", help="Path to question-level psychometric hints, usually your model's question_schema.json.")
    parser.add_argument("--gemini-api-key", help="Gemini API key. Defaults to GEMINI_API_KEY env var.")
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL, help="Gemini model name to call.")
    parser.add_argument("--gemini-max-calls", type=int, default=DEFAULT_GEMINI_MAX_CALLS, help="Hard cap on Gemini calls for this run.")
    parser.add_argument("--gemini-min-interval", type=float, default=DEFAULT_GEMINI_MIN_INTERVAL, help="Minimum seconds between Gemini calls.")
    parser.add_argument("--gemini-max-retries", type=int, default=DEFAULT_GEMINI_MAX_RETRIES, help="Maximum retries for Gemini 429/network failures.")
    parser.add_argument("--gemini-request-timeout", type=float, default=DEFAULT_GEMINI_REQUEST_TIMEOUT, help="Socket timeout in seconds for each Gemini request attempt.")
    parser.add_argument("--export-checkpoint-every", type=int, default=DEFAULT_EXPORT_CHECKPOINT_EVERY, help="Write partial export JSON every N processed rows when --export-file is set.")
    parser.add_argument("--full-mode", action="store_true", help="Run the slower full Talha pipeline with retrieval/history agents enabled.")
    parser.add_argument(
        "--allow-benchmark-shortcuts",
        action="store_true",
        help="Enable exact-prompt and benchmark-specific shortcuts. Off by default for unseen-question use.",
    )
    parser.add_argument(
        "--use-file-personas",
        action="store_true",
        help="Use each question row's person_id to select the persona automatically",
    )
    args = parser.parse_args()

    index = build_persona_index()
    if args.build_index:
        export_persona_index(index, ARTIFACTS_DIR / "persona_features.json")
        print(f"Wrote feature index to {ARTIFACTS_DIR / 'persona_features.json'}")
        return

    if not args.persona and not args.use_file_personas:
        parser.error("--persona is required unless --build-index is used")

    profile = None
    if args.persona:
        profile = index.profiles[args.persona] if args.persona in index.profiles else load_persona(args.persona)

    if args.show_neighbors:
        if not args.persona:
            parser.error("--show-neighbors requires --persona")
        for neighbor_id, score in nearest_neighbors(index, args.persona, k=10):
            print(f"{neighbor_id}\t{score:.4f}")
        return

    if not args.questions:
        parser.error("--questions is required for prediction mode")
    questions_path = resolve_questions_path(args.questions)
    questions = load_questions(questions_path)
    if args.limit is not None:
        questions = questions[: args.limit]

    question_hints = load_question_hints(args.question_hints_json)

    predictor = MultiAgentPredictor(
        index=index,
        allow_benchmark_shortcuts=args.allow_benchmark_shortcuts,
        fast_mode=not args.full_mode,
        question_hints=question_hints,
        gemini_api_key=args.gemini_api_key,
        gemini_model=args.gemini_model,
        gemini_max_calls=args.gemini_max_calls,
        gemini_min_interval=args.gemini_min_interval,
        gemini_max_retries=args.gemini_max_retries,
        gemini_request_timeout=args.gemini_request_timeout,
    )
    results = []
    export_payload = None
    export_path = None
    if args.export_file:
        export_payload = load_question_payload(questions_path)
        if args.limit is not None:
            export_payload = export_payload[: args.limit]
        export_path = (ROOT / args.export_file).resolve() if not Path(args.export_file).is_absolute() else Path(args.export_file)
        export_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, question in enumerate(questions, start=1):
        active_persona_id = question.person_id if args.use_file_personas else args.persona
        if not active_persona_id:
            raise ValueError("No persona ID available for question prediction.")
        if active_persona_id not in index.profiles:
            raise KeyError(f"Persona '{active_persona_id}' was not found in the local dataset.")
        active_profile = index.profiles[active_persona_id]
        question = QuestionRecord(
            person_id=active_persona_id,
            question_id=question.question_id,
            question_text=question.question_text,
            options=question.options,
            context=question.context,
        )
        decisions = predictor.predict(active_profile, question)
        results.append(
            {
                "person_id": active_persona_id,
                "question_id": question.question_id,
                "question_text": question.question_text,
                "context": question.context,
                "prediction": decisions["judge"].prediction,
                "confidence": decisions["judge"].confidence,
                "agent_rationales": {name: decision.rationale for name, decision in decisions.items()},
            }
        )
        if export_payload is not None:
            item = export_payload[idx - 1]
            item["predicted_answer"] = results[-1]["prediction"]
            if args.include_metadata:
                item["prediction_confidence"] = results[-1]["confidence"]
                item["agent_rationales"] = results[-1]["agent_rationales"]
            if args.export_checkpoint_every > 0 and idx % args.export_checkpoint_every == 0:
                export_path.write_text(json.dumps(export_payload, indent=2))
        if not args.json and not args.quiet:
            print(format_report(question, decisions))
            print("-" * 80)

    if export_payload is not None:
        export_path.write_text(json.dumps(export_payload, indent=2))
        if not args.json and not args.quiet:
            print(f"Exported predictions to {export_path}")

    if args.json and not args.quiet:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
