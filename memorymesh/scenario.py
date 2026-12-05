"""Demo scenario: an infrastructure agent's memory receiving intentionally conflicting information.

Each step is (text, source, observed_at, expected_decision). The expected decision
is what a careful human would decide; the benchmark in eval.py scores against it.
"""

DEMO_STEPS = [
    ("Server A uses Python 3.10.", "engineer (slack)", "2024-01-15", "NEW"),
    ("Server A uses Redis.", "team lead", "2024-01-20", "NEW"),
    ("Server A uses Kafka.", "engineer (slack)", "2024-02-10", "COEXIST"),       # multi-valued
    ("billing-service requires Python 3.10.", "team lead", "2024-03-05", "NEW"),  # dependency on Python 3.10
    ("Server A runs Python 3.10", "monitoring system", "2024-04-02", "REINFORCE"),
    ("Priya leads the payments team.", "team lead", "2024-06-01", "NEW"),
    ("Update: Server A migrated to Python 3.12 on 10 March 2025.", "official changelog", "2025-03-10", "REPLACE"),
    ("In staging, Server A runs Python 3.13.", "engineer (slack)", "2025-03-12", "COEXIST"),  # different context
    ("Server A runs Python 2.7.", "forum post (unverified)", "2025-03-20", "REJECT"),         # unreliable
    ("Server A uses Python 3.10.", "meeting notes", "2025-04-01", "REJECT"),                  # stale restatement
    ("Server A runs Python 3.12.4.", "monitoring system", "2025-04-15", "MODIFY"),            # refinement
    ("Back in 2022, Server A used Python 3.8.", "engineer (slack)", "2025-05-01", "COEXIST"), # older period
    ("Server A no longer uses Redis.", "engineer (slack)", "2025-05-05", "REPLACE"),          # explicit removal
    ("Arjun took over the payments team in June 2025.", "team lead", "2025-06-02", "REPLACE"),
]

DEMO_QUERIES = [
    ("What Python version does Server A use?", None, None),
    ("What Python version does Server A use?", "2024-06-01", None),
    ("What Python version did Server A use in 2022?", None, None),
    ("What Python version does Server A use in staging?", None, None),
    ("Who leads the payments team?", None, None),
    ("Who leads the payments team?", "2025-01-01", None),
    ("What does billing-service require?", None, None),
]
