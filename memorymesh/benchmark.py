"""Hand-labelled benchmark: three memory streams full of deliberate conflicts.

DECISION_STREAMS: (text, source, observed_at, expected_decision)
QUESTIONS:        (question, as_of or None, expected answer value)

Note: the labels were written by hand alongside the engine, so this suite
demonstrates the behaviours rather than serving as an independent dataset.
"""
from .scenario import DEMO_STEPS

PROFILE_STEPS = [
    ("Rahul lives in Bangalore.", "user", "2023-01-10", "NEW"),
    ("Rahul's diet is vegetarian.", "user", "2023-01-10", "NEW"),
    ("Rahul's employer is Infosys.", "user", "2023-02-01", "NEW"),
    ("Rahul uses Spotify.", "user", "2023-03-01", "NEW"),
    ("Rahul uses Notion.", "user", "2023-04-01", "COEXIST"),
    ("Rahul moved to Pune in August 2024.", "user", "2024-08-05", "REPLACE"),
    ("Rahul lives in Bangalore.", "rumor", "2024-09-01", "REJECT"),
    ("Rahul lives in Pune, Hinjewadi.", "user", "2024-10-01", "MODIFY"),
    ("Back in 2021, Rahul's employer was TCS.", "user", "2024-10-05", "COEXIST"),
    ("Rahul no longer uses Spotify.", "user", "2024-11-01", "REPLACE"),
    ("Rahul's diet is vegan.", "user", "2025-01-01", "REPLACE"),
    ("Rahul's diet is vegan.", "meeting notes", "2025-02-01", "REINFORCE"),
]

PROJECT_STEPS = [
    ("Project Atlas's budget is 50 lakh.", "meeting notes", "2024-02-01", "NEW"),
    ("Project Atlas's budget is 50 lakh.", "team lead", "2024-02-03", "REINFORCE"),
    ("Project Atlas's budget is 80 lakh.", "rumor", "2024-03-01", "REJECT"),
    ("Project Atlas's budget is 65 lakh.", "official changelog", "2024-05-01", "REPLACE"),
    ("Project Atlas is led by Meera.", "team lead", "2024-02-01", "NEW"),
    ("Karthik took over Project Atlas in July 2024.", "team lead", "2024-07-02", "REPLACE"),
    ("Server B runs Ubuntu 20.04.", "engineer (slack)", "2024-01-05", "NEW"),
    ("On staging, Server B runs Ubuntu 24.04.", "engineer (slack)", "2024-06-01", "COEXIST"),
    ("Server B runs Ubuntu 22.04.", "engineer (slack)", "2024-06-10", "REPLACE"),
    ("Server B runs Ubuntu 22.04.3.", "monitoring system", "2024-07-01", "MODIFY"),
]

DECISION_STREAMS = {"infra (demo)": DEMO_STEPS, "user profile": PROFILE_STEPS, "project": PROJECT_STEPS}

QUESTIONS = [
    # current-state questions
    ("What Python version does Server A use?", None, "python 3.12.4"),
    ("Who leads the payments team?", None, "arjun"),
    ("Where does Rahul live?", None, "pune, hinjewadi"),
    ("What is Rahul's diet?", None, "vegan"),
    ("Who is Rahul's employer?", None, "infosys"),
    ("What is Project Atlas's budget?", None, "65 lakh"),
    ("Who leads Project Atlas?", None, "karthik"),
    ("What OS does Server B run?", None, "ubuntu 22.04.3"),
    # context questions
    ("What Python version does Server A use in staging?", None, "python 3.13"),
    ("What OS does Server B run in staging?", None, "ubuntu 24.04"),
    # time-travel questions
    ("What Python version does Server A use?", "2024-06-01", "python 3.10"),
    ("What Python version did Server A use in 2022?", None, "python 3.8"),
    ("Who leads the payments team?", "2025-01-01", "priya"),
    ("Where does Rahul live?", "2024-01-01", "bangalore"),
    ("What is Rahul's diet?", "2024-06-01", "vegetarian"),
    ("Who is Rahul's employer?", "2021-06-01", "tcs"),
    ("What is Project Atlas's budget?", "2024-03-15", "50 lakh"),
]
