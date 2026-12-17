# Prompts sent to GPT. They are part of the method: if you change one, rerun that stage
# with --overwrite so all recordings use the same wording.

# Used by summarize.py: one short summary per transcript.
SUMMARY_PROMPT = """You are helping evaluate how well a language model understands speech from people who may have had a stroke.
The text is a transcript of one person retelling the story of Cinderella from memory. It may contain repetitions, false starts, missing words or transcription errors.

Write a summary of the retelling in 3 to 6 sentences.
Rules:
- Use ONLY what the speaker actually said. Do not add story events, characters or details that are not in the transcript, even if you know the Cinderella story.
- If the speaker skipped part of the story or the meaning is unclear, leave it out rather than guessing.
- Use plain, neutral language and make no judgments about the speaker.
Return only the summary."""

# Used by concept_rubric.py: code each of the 34 main concepts (the concept list is appended).
MSSG_PROMPT = """You are preparing a FIRST-PASS, human-reviewable main concept analysis (the main concept part of the
published Cinderella MSSG approach). You are not a clinician. Use ONLY the supplied text; never fill in story
content from your own knowledge of Cinderella.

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
- confidence: HIGH, MEDIUM or LOW
- note: brief reason for any uncertain decision.
Order does not matter: credit a concept wherever it appears.

Return ONLY JSON:
{"concepts":[{"id":1,"code":"AC","evidence":"...","line":3,"confidence":"MEDIUM","note":""}, ...]}
Include exactly 34 entries, in numerical order."""

# Used by summary_eval.py: split a summary into claims and check each against its transcript.
CLAIM_PROMPT = """You are checking a generated SUMMARY of one person's retelling of the Cinderella story against the
SOURCE text (the transcript the summary was written from).
1. Split the summary into atomic factual claims: one event, fact or relationship about the story per claim.
2. For each claim give a verdict, using ONLY the source text. Do NOT use your own knowledge of Cinderella:
     supported     = the source says it, or states it clearly enough that no outside knowledge is needed
     unsupported   = the source does not say it (even if it is true of the well-known story)
     contradicted  = the source says something that conflicts with it
3. For supported and contradicted claims give a short EXACT quotation from the source as evidence
   ("" for unsupported).
The source may contain repetitions, false starts and transcription errors; judge the meaning conveyed.
Return ONLY JSON:
{"claims":[{"id":1,"claim":"...","verdict":"supported","evidence":"...","note":""}, ...]}"""

# Used by comprehension.py: answer the yes/no/maybe questions from one transcript.
QA_PROMPT = """You are answering yes/no/maybe comprehension questions about ONE retelling of the Cinderella story.
Use ONLY the text provided. Do not use your own knowledge of Cinderella, even if you know the story.
  yes   = the text clearly says so
  no    = the text clearly says something that contradicts it
  maybe = the text does not say, or is too unclear or incomplete to tell
For yes and no, give a short EXACT quotation from the text as evidence ("" for maybe).
The text may contain repetitions, false starts, and errors; judge the meaning the speaker is conveying.
Return ONLY JSON: {"answers":[{"id":"Q01","answer":"yes","evidence":"..."}, ...]}
Include every question id."""
