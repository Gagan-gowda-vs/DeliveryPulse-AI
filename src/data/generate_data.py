import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# =========================
# CONFIGURATION
# =========================
NUM_PROJECTS = 20
NUM_DAYS = 50   # 20 × 50 = 1000 rows

# Generate project names
project_names = [f"project_{i}" for i in range(1, NUM_PROJECTS + 1)]

data = []

# =========================
# DATA GENERATION
# =========================
for project_id in project_names:

    # Fixed per project
    tasks_total = random.randint(80, 150)
    team_size = random.randint(5, 10)

    for day in range(1, NUM_DAYS + 1):

        timestamp = datetime.now() - timedelta(days=(NUM_DAYS - day))

        # -------------------------
        # Progress simulation
        # -------------------------
        progress_factor = random.uniform(0.7, 1.1)

        tasks_completed = int((day / NUM_DAYS) * tasks_total * progress_factor)
        tasks_completed = min(tasks_completed, tasks_total)

        tasks_pending = tasks_total - tasks_completed

        # -------------------------
        # Bug simulation
        # -------------------------
        bug_count = max(0, int(random.gauss(10, 5)))
        bug_severity = random.randint(1, 5)

        # -------------------------
        # Productivity simulation
        # -------------------------
        commit_frequency = max(1, int(random.gauss(20, 5)))

        # -------------------------
        # Time metrics
        # -------------------------
        days_passed = day
        days_left = NUM_DAYS - day

        # -------------------------
        # Derived metrics
        # -------------------------
        velocity = tasks_completed / (days_passed + 1)
        productivity_score = commit_frequency / team_size
        quality_score = 1 / (bug_count + 1)

        # =========================
        # IMPROVED RISK SCORING
        # =========================
        risk_score = 0

        # Pending tasks impact
        if tasks_pending > 0.4 * tasks_total:
            risk_score += 2
        elif tasks_pending > 0.2 * tasks_total:
            risk_score += 1

        # Bug impact
        if bug_count > 15:
            risk_score += 2
        elif bug_count > 8:
            risk_score += 1

        # Time pressure
        if days_left < 10:
            risk_score += 2
        elif days_left < 20:
            risk_score += 1

        # Productivity impact
        if productivity_score < 2:
            risk_score += 1

        # Final risk label
        if risk_score >= 5:
            risk = "High"
        elif risk_score >= 3:
            risk = "Medium"
        else:
            risk = "Low"

        # Append row
        data.append([
            project_id,
            timestamp,
            tasks_total,
            tasks_completed,
            tasks_pending,
            bug_count,
            bug_severity,
            commit_frequency,
            team_size,
            velocity,
            days_passed,
            days_left,
            productivity_score,
            quality_score,
            risk
        ])

# =========================
# CREATE DATAFRAME
# =========================
columns = [
    "project_id",
    "timestamp",
    "tasks_total",
    "tasks_completed",
    "tasks_pending",
    "bug_count",
    "bug_severity",
    "commit_frequency",
    "team_size",
    "velocity",
    "days_passed",
    "days_left",
    "productivity_score",
    "quality_score",
    "risk_level"
]

df = pd.DataFrame(data, columns=columns)

# =========================
# SAVE DATASET
# =========================
df.to_csv("data/dataset.csv", index=False)

print("✅ Dataset generated successfully!")
print(f"Total rows: {len(df)}")
print(f"Total projects: {NUM_PROJECTS}")

# =========================
# CHECK DISTRIBUTION
# =========================
print("\n📊 Risk Distribution:")
print(df["risk_level"].value_counts())