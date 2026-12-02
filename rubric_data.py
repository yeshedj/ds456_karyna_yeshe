"""Rubric content: the Cinderella main-concept checklist, scoring weights, prompts, and the
yes/no/maybe question bank.

From the paper (Dutta et al., 2025, Table 4): main concept codes AC / AI / IC / II / AB and the composite
(3 x AC) + (2 x AI) + (2 x IC) + (1 x II), plus a sequencing score for the Cinderella retell.
NOT from the paper: the 34 one-line concept wordings and the 0-3 sequencing rules below were carried over from
your earlier script (they come from Greenslade et al., 2020). Check them against that article before reporting.
Everything the model produces from this file is a FIRST-PASS annotation for human review.
"""

MSSG_CONCEPTS = [
    "Dad remarried a woman with two daughters.",
    "Cinderella lives with stepmother and/or stepsisters.",
    "Stepmother and/or stepsisters were mean to Cinderella.",
    "Cinderella was a servant to the stepmother and stepsisters.",
    "Cinderella has to do all the housework.",
    "The king thinks the prince should get married.",
    "King announces there is going to be a ball in honor of son who needs to find wife.",
    "They got an invitation to the ball.",
    "They are excited about the ball.",
    "Cinderella is told by the stepmother she cannot go to the ball unless/because/until (insert reason).",
    "The stepsisters tore her dress.",
    "Stepmother and/or stepsisters went to the ball.",
    "Cinderella was upset.",
    "A fairy godmother appeared to Cinderella.",
    "The fairy godmother makes item(s) turn into item(s).",
    "The fairy godmother makes Cinderella into a beautiful princess.",
    "Cinderella went to the ball in the coach.",
    "She knew she had to be home by midnight because everything will turn back at midnight.",
    "The prince and Cinderella danced around the room.",
    "Prince falls in love with Cinderella.",
    "Cinderella realized it is midnight.",
    "She ran down the stairs.",
    "As she is running down the stairs she lost one of the glass slippers.",
    "Everything turns back to its original form.",
    "Prince finds Cinderella's shoe.",
    "She returned home in time.",
    "The prince searched door to door for Cinderella.",
    "Prince comes to Cinderella's house.",
    "The stepsisters try on the glass slipper.",
    "The slipper didn't fit the stepsisters.",
    "He put the slipper on Cinderella's foot.",
    "The slipper fits Cinderella perfectly.",
    "Cinderella and the prince were married.",
    "Cinderella and the prince lived happily ever after.",
]

# Main-concept scoring weights (Dutta et al., 2025, Table 4): (3*AC)+(2*AI)+(2*IC)+(1*II)
MSSG_CODES = {"AC": 3, "AI": 2, "IC": 2, "II": 1, "AB": 0}

MSSG_PROMPT = """You are preparing a FIRST-PASS, human-reviewable annotation for the published Cinderella
Main Concept, Sequencing and Story Grammar (MSSG) approach. You are not a clinician. Use ONLY the supplied
text; never fill in story content from your own knowledge of Cinderella.

For EACH of the 34 numbered main concepts return:
- code: AC, AI, IC, II or AB
    AC = all essential elements conveyed accurately
    AI = some essential elements omitted, but everything produced is accurate
    IC = all essential elements present but at least one is inaccurate
    II = at least one essential element omitted AND at least one produced element inaccurate
    AB = no part of the concept produced
  The one-line concept descriptions are NOT the full official element checklist. When you cannot tell,
  choose the more conservative code and set confidence LOW.
- evidence: a short EXACT quotation from the text, or "" if AB
- line: the 1-based line number of the first occurrence, or null if AB
- sequence_score: 3 = in logical order; 2 = out of order but the speaker signals a repair/backtrack;
  1 = out of order with no signal; 0 = absent. Allowed reorderings: 3-5 any order; 6-8 any order;
  9 may follow 7 or 8; 10/11 interchangeable (unless 10 is an attempt, then 10 precedes 11); 13 may follow
  10, 11 or 12; 15/16 any order; 19/20 any order; 24-26 any order. Do not penalize a concept because
  earlier concepts are missing.
- confidence: HIGH, MEDIUM or LOW
- note: brief reason for any uncertain decision.

Return ONLY JSON:
{"concepts":[{"id":1,"code":"AC","evidence":"...","line":3,"sequence_score":3,"confidence":"MEDIUM","note":""}, ...]}
Include exactly 34 entries, in numerical order."""

# ---------------------------------------------------------------------------
# Yes / no / maybe comprehension questions
# ---------------------------------------------------------------------------
# yes = the text clearly says so | no = the text contradicts it | maybe = not stated / too unclear.
# Each content question links to ONE main concept (mc) so a provisional answer key can be derived from the
# main-concept coding of the human transcript (AC/AI -> yes, IC/II -> no, AB -> maybe).
# The 2 control questions cannot be answered from any retelling: the right answer is always "maybe"
# (they catch a model answering from memory of the fairy tale instead of from the transcript).
_Q = "Based only on this retelling, "
QUESTIONS = [
    # id,   segment, type, concepts, expected, text
    ("Q01", 1, "SMI", [2], "yes", _Q + "does Cinderella live with her stepmother and/or stepsisters?"),
    ("Q02", 1, "SMI", [3], "no", _Q + "are the stepmother and/or stepsisters nice to Cinderella?"),
    ("Q03", 1, "SMI", [4], "yes", _Q + "is Cinderella a servant for the stepmothers and stepsisters?"),
    ("Q04", 2, "SMI", [6, 7], "yes", _Q + "does the prince need to find a wife?"),
    ("Q05", 3, "SMI", [10, 12], "no", _Q + "does Cinderella stay home from the ball?"),
    ("Q06", 4, "SMI", [19], "no", _Q + "does the prince dance with the stepmother?"),
    ("Q07", 6, "SMI", [34], "yes", _Q + "do Cinderella and the prince live happily ever after?"),
    ("Q08", 5, "SMI", [20, 25, 27], "yes", _Q + "does the prince use the glass slipper to find the girl he loves?"),
    ("Q09", 2, "SD", [8], "yes", _Q + "do they get an invitation to the ball?"),
    ("Q10", 2, "SD", [10], "no", _Q + "does the stepmother tell Cinderella she can go to the ball?"),
    ("Q11", 3, "SD", [14, 15], "yes", _Q + "does the fairy godmother use magic to help Cinderella?"),
    ("Q12", 4, "SD", [18], "no", _Q + "does Cinderella have to leave the ball by morning?"),
    ("Q13", 5, "SD", [22, 23], "yes", _Q + "does Cinderella lose her glass slipper running down the stairs?"),
    ("Q14", 5, "SD", [25], "yes", _Q + "does the prince find the shoe?"),
    ("Q15", 6, "SD", [30], "no", _Q + "does the slipper fit the stepsisters?"),
    ("Q16", 4, "SD", [17], "no", _Q + "does Cinderella travel to the ball on a horse?"),
    ("Q17", 2, "IMI", [7, 8], "maybe", _Q + "does the king invite the whole kingdom to the ball?"),
    ("Q18", 3, "IMI", [14, 15, 16], "yes", _Q + "is the fairy godmother nice to Cinderella?"),
    ("Q19", 3, "IMI", [16], "yes", _Q + "does Cinderella turn into a princess?"),
    ("Q20", 4, "IMI", [20], "no", _Q + "does the prince fall in love with one of the stepsisters?"),
    ("Q21", 5, "IMI", [27], "yes", _Q + "does the prince search the whole kingdom for Cinderella after the ball?"),
    ("Q22", 6, "IMI", [27, 29], "maybe", _Q + "does every girl in the kingdom try on the glass slipper?"),
    ("Q23", 6, "IMI", [33, 34], "yes", _Q + "does Cinderella's life change after the prince finds her?"),
    ("Q24", 6, "IMI", [33], "maybe", _Q + "are the stepmother and/or stepsisters happy for Cinderella?"),
    ("Q25", 2, "ID", [10], "yes", _Q + "is Cinderella unable to attend the ball because her stepmother does not want her to go?"),
    ("Q26", 3, "ID", [16], "yes", _Q + "is Cinderella beautiful?"),
    ("Q27", 6, "ID", [32], "yes", _Q + "does the fact that the slipper fits Cinderella prove that she is the woman from the ball?"),
    ("Q28", 6, "ID", [28, 31], "maybe", _Q + "does the prince recognize Cinderella immediately?"),
    ("Q29", 3, "ID", [14], "maybe", _Q + "does the fairy godmother help Cinderella because she hates the stepmother?"),
    ("Q30", 5, "ID", [21, 22, 23], "yes", _Q + "does Cinderella lose her slipper because she is in a hurry?"),
    ("Q31", 6, "ID", [33, 34], "maybe", _Q + "does Cinderella want to marry the prince?"),
    ("Q32", 6, "ID", [6, 33], "maybe", _Q + "is the king happy that the prince finds a wife?"),
]
ANSWERS = ("yes", "no", "maybe")

QA_PROMPT = """You are answering yes/no/maybe comprehension questions about ONE retelling of the Cinderella story.
Use ONLY the text provided. Do not use your own knowledge of Cinderella, even if you know the story.
  yes   = the text clearly says so
  no    = the text clearly says something that contradicts it
  maybe = the text does not say, or is too unclear or incomplete to tell
For yes and no, give a short EXACT quotation from the text as evidence ("" for maybe).
The text may contain repetitions, false starts, and errors; judge the meaning the speaker is conveying.
Return ONLY JSON: {"answers":[{"id":"Q01","answer":"yes","evidence":"..."}, ...]}
Include every question id."""

SUMMARY_PROMPT = """You are helping evaluate how well a language model understands speech from people who may have had a stroke.
The text is a transcript of one person retelling the story of Cinderella from memory. It may contain repetitions, false starts, missing words or transcription errors.

Write a summary of the retelling in 3 to 6 sentences.
Rules:
- Use ONLY what the speaker actually said. Do not add story events, characters or details that are not in the transcript, even if you know the Cinderella story.
- If the speaker skipped part of the story or the meaning is unclear, leave it out rather than guessing.
- Use plain, neutral language and make no judgments about the speaker.
Return only the summary."""
