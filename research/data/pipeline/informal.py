"""Informal AI text tasks (style diversity): notes, summaries, how-tos, emails on everyday topics.

Topics and prompt wordings are written here; nothing comes from any user document. Each task gets
a group_id `inf:<n>` that decides its split like any other document (splits.base_split).
"""
from __future__ import annotations

import hashlib

import numpy as np

from .splits import base_split

TOPICS = [
    "meal prepping for a busy week", "starting to run as a beginner", "keeping houseplants alive",
    "saving money on groceries", "planning a weekend trip to a nearby city", "learning to cook rice properly",
    "setting up a home office", "getting better sleep", "training a puppy to walk on a lead",
    "preparing for a job interview", "decluttering a small flat", "choosing a second-hand bike",
    "the causes of the French Revolution", "how vaccines train the immune system", "photosynthesis",
    "supply and demand", "the water cycle", "how compound interest works", "the basics of Python lists",
    "what a mortgage is", "the main ideas of stoicism", "how the heart pumps blood",
    "plate tectonics and earthquakes", "the difference between weather and climate",
    "how a bill becomes law", "the rules of chess for beginners", "what inflation means for savings",
    "how to write a good cover letter", "learning a new language with apps", "reducing screen time",
    "organising a birthday party", "a book club meeting about a mystery novel", "a team meeting about a delayed project",
    "a visit to the dentist", "moving to a new city", "renewing a passport", "fixing a leaking tap",
    "brewing pour-over coffee", "budgeting with a spreadsheet", "the history of the bicycle",
    "how solar panels work", "composting at home", "what machine learning is", "basic first aid for burns",
    "stretching after a workout", "planning a vegetable garden", "how to change a flat tyre",
    "preparing for an exam in two weeks", "a podcast episode about productivity", "a documentary about the ocean",
    "the pros and cons of electric cars", "how to back up a phone", "writing a weekly to-do list",
    "a lecture on the Roman Empire", "a lecture on probability basics", "a lecture on cell division",
    "a lecture on the Industrial Revolution", "a chapter about habits and motivation", "a talk about public speaking",
    "a recipe for lentil soup", "hosting friends for dinner", "choosing a laptop for university",
    "a hike in the mountains", "a museum visit", "a concert last weekend", "the first week at a new job",
    "a conversation with a landlord about repairs", "asking a professor for an extension",
    "returning a faulty product", "a neighbour's noisy renovation", "cancelling a gym membership",
    "how bees make honey", "why the sky is blue", "how the internet routes data", "how credit scores work",
    "the basics of photography exposure", "learning guitar chords", "making sourdough bread",
    "meditation for beginners", "travel packing for a week", "time zones and jet lag",
    "how elections are counted", "the life cycle of a star", "how antibiotics work", "the basics of SQL joins",
    "a summary of a news story about local transport", "a summary of a TED-style talk on creativity",
    "notes from a parent-teacher meeting", "notes on a car service appointment", "planning a wedding guest list",
    "a family recipe passed down", "volunteering at a food bank", "learning to swim as an adult",
    "a trip to the farmers' market", "caring for an elderly parent", "picking a phone plan",
]
FORMATS = {
    "note": ["Write a short personal note to yourself about {t}.", "Jot down personal notes about {t}, the way someone writes in a notes app."],
    "study": ["Write study notes summarising {t}.", "Make revision notes on {t} for a student."],
    "summary": ["Write a short summary of {t}.", "Summarise {t} in plain language."],
    "howto": ["Explain how to approach {t}, step by step, in a casual tone.", "Give practical tips on {t}."],
    "email": ["Write an informal email to a friend about {t}.", "Write a short email to a colleague about {t}."],
    "reflection": ["Write a short diary-style reflection about {t}.", "Write a few casual thoughts about {t}."],
}
LAYOUTS = {"plain": "Use plain paragraphs only, no headings, no bullet points, no markdown.",
           "bullets": "Use short bullet points.",
           "headed": "Use a couple of short headings with text under each."}
LENGTHS = ((40, 80), (80, 150), (150, 250), (250, 400))
LENGTH_P = (0.25, 0.3, 0.3, 0.15)


def tasks(n: int, model_key: str, held_out_only: bool, seed: int) -> list[dict]:
    """Deterministic informal tasks; ids differ per model, held-out tasks only from the test split."""
    out, k = [], 0
    salt = int(hashlib.sha1(f"{model_key}|{seed}".encode()).hexdigest()[:8], 16)
    while len(out) < n:
        gid = f"inf:{model_key}:{k}"
        k += 1
        if held_out_only and base_split(gid) != "test":
            continue
        rng = np.random.default_rng(salt + k)
        fmt = str(rng.choice(list(FORMATS)))
        lay = "plain" if fmt == "email" else str(rng.choice(list(LAYOUTS), p=(0.5, 0.25, 0.25)))
        lo, hi = LENGTHS[rng.choice(len(LENGTHS), p=LENGTH_P)]
        words = int(rng.integers(lo, hi + 1))
        topic = str(rng.choice(TOPICS))
        msg = (rng.choice(FORMATS[fmt]).format(t=topic) + f" About {words} words. "
               + LAYOUTS[lay] + " Output only the text.")
        out.append({"paper_id": gid, "group_id": gid, "domain": f"informal:{fmt}",
                    "prompt": msg, "tag": f"{fmt}|{lay}|words={words}|topic={topic}",
                    "temperature": float(rng.choice((0.7, 0.9, 1.0)))})
    return out
