# Rubric content: the 34 Cinderella main concepts, their scoring weights,
# and the yes/no/maybe comprehension questions.
#
# Main concept codes and the composite score follow Dutta et al. (2025), Table 4.
# The concept wordings are from Greenslade et al. (2020).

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

# Points per code: composite = 3*AC + 2*AI + 2*IC + 1*II (max 102)
#   AC accurate & complete, AI accurate & incomplete, IC inaccurate & complete,
#   II inaccurate & incomplete, AB absent
MSSG_CODES = {"AC": 3, "AI": 2, "IC": 2, "II": 1, "AB": 0}

# Each question: (id, story segment, type, linked concept numbers, expected answer, text)
# Types: SMI stated main idea, SD stated detail, IMI implied main idea, ID implied detail.
# Questions with "maybe" as the expected answer can't be answered from a retelling.
# They check that GPT isn't filling in the fairy tale from memory.
_Q = "Based only on this retelling, "
QUESTIONS = [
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
