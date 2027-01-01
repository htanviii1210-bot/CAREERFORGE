
import sqlite3
import pandas as pd
from pathlib import Path

# Database location
DB_PATH = Path(__file__).parent / "careerforge.db"


# Connect to database
def get_connection():
    return sqlite3.connect(DB_PATH)


# Create database tables
def initialize_database():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS profile (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            full_name TEXT,
            college TEXT,
            degree TEXT,
            branch TEXT,
            graduation_year INTEGER,
            email TEXT,
            github TEXT,
            linkedin TEXT,
            career_goal TEXT
        )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS internships (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        company TEXT NOT NULL,
        role TEXT NOT NULL,
        application_date TEXT NOT NULL,
        status TEXT NOT NULL
    )
""")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS dsa_problems (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            problem_name TEXT NOT NULL,
            topic TEXT,
            difficulty TEXT,
            date_solved TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_name TEXT NOT NULL,
            technology TEXT,
            status TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS skills (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            skill_name TEXT NOT NULL,
            status TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_goals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            goal TEXT NOT NULL,
            goal_date TEXT,
            completed INTEGER DEFAULT 0
        )
    """)

    conn.commit()
    conn.close()


# Add a DSA problem
def add_dsa_problem(problem_name, topic, difficulty, date_solved):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO dsa_problems
        (problem_name, topic, difficulty, date_solved)
        VALUES (?, ?, ?, ?)
    """, (problem_name, topic, difficulty, date_solved))

    conn.commit()
    conn.close()


# Retrieve DSA problems
def get_dsa_problems():
    conn = get_connection()

    df = pd.read_sql_query(
        "SELECT * FROM dsa_problems ORDER BY id DESC",
        conn
    )

    conn.close()
    return df



# PROJECT FUNCTIONS

def add_project(project_name, technology, status):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO projects (project_name, technology, status)
        VALUES (?, ?, ?)
    """, (project_name, technology, status))

    conn.commit()
    conn.close()


def get_projects():
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM projects ORDER BY id DESC", conn
    )
    conn.close()
    return df


# SKILL FUNCTIONS

def add_skill(skill_name, status):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO skills (skill_name, status)
        VALUES (?, ?)
    """, (skill_name, status))

    conn.commit()
    conn.close()


def get_skills():
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM skills ORDER BY id DESC", conn
    )
    conn.close()
    return df


# DAILY GOAL FUNCTIONS

def add_daily_goal(goal, goal_date):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO daily_goals (goal, goal_date)
        VALUES (?, ?)
    """, (goal, goal_date))

    conn.commit()
    conn.close()


def get_daily_goals():
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM daily_goals ORDER BY id DESC", conn
    )
    conn.close()
    return df


def complete_daily_goal(goal_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE daily_goals
        SET completed = 1
        WHERE id = ?
    """, (goal_id,))

    conn.commit()
    conn.close()


def add_internship(company, role, application_date, status):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO internships
        (company, role, application_date, status)
        VALUES (?, ?, ?, ?)
    """, (company, role, application_date, status))

    conn.commit()
    conn.close()


def get_internships():
    conn = get_connection()

    df = pd.read_sql_query(
        "SELECT * FROM internships ORDER BY id DESC",
        conn
    )

    conn.close()
    return df


def update_internship(internship_id, company, role, application_date, status):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE internships
        SET company = ?,
            role = ?,
            application_date = ?,
            status = ?
        WHERE id = ?
    """, (company, role, application_date, status, internship_id))

    conn.commit()
    conn.close()


def delete_internship(internship_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM internships WHERE id = ?",
        (internship_id,)
    )

    conn.commit()
    conn.close()

# PROFILE FUNCTIONS

def save_profile(
    full_name,
    college,
    degree,
    branch,
    graduation_year,
    email,
    github,
    linkedin,
    career_goal
):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT OR REPLACE INTO profile
        (id, full_name, college, degree, branch,
         graduation_year, email, github, linkedin, career_goal)
        VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        full_name,
        college,
        degree,
        branch,
        graduation_year,
        email,
        github,
        linkedin,
        career_goal
    ))

    conn.commit()
    conn.close()


def get_profile():
    conn = get_connection()

    df = pd.read_sql_query(
        "SELECT * FROM profile WHERE id = 1",
        conn
    )

    conn.close()

    if not df.empty:
        return df.iloc[0].to_dict()

    return None
