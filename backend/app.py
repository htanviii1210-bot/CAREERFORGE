
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.tree import DecisionTreeRegressor

from db import (
    initialize_database,
    add_dsa_problem,
    get_dsa_problems,
    add_project,
    get_projects,
    add_skill,
    get_skills,
    add_daily_goal,
    get_daily_goals,
    complete_daily_goal,
    add_internship,
    get_internships,
    update_internship,
    delete_internship,
    save_profile,
    get_profile
)

# PAGE CONFIGURATION

st.set_page_config(
    page_title="CareerForge",
    layout="wide"
)

initialize_database()

st.sidebar.title("CareerForge")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Readiness Assessment",
        "Progress Tracker",
        "Internship Tracker",
        "My Profile"
    ]
)


# LOAD DATASET

@st.cache_data
def load_data():
    data_path = Path(__file__).parent / "students_regression.csv"
    return pd.read_csv(data_path)

df = load_data()


# TRAIN MODEL

@st.cache_resource
def train_model(data):
    features = data[["CGPA", "DSA_Problems", "Projects"]]
    target = data["Internship_Readiness_Score"]

    model = DecisionTreeRegressor(
        max_depth=5,
        min_samples_leaf=5,
        random_state=42
    )

    model.fit(features, target)
    return model

model = train_model(df)


# READINESS ASSESSMENT PAGE

if page == "Readiness Assessment":

    st.title("Internship Readiness Assessment")
    st.subheader("Evaluate your current profile")

    st.write(
        "Evaluate your current profile and discover areas "
        "where you can improve your internship readiness."
    )

    st.info(
        "This is an educational prototype trained on synthetic data. "
        "Its score is not a real-world internship selection probability."
    )

    st.header("Enter Your Profile")

    cgpa = st.number_input(
        "Your CGPA",
        min_value=0.0,
        max_value=10.0,
        value=7.5,
        step=0.1
    )

    dsa_problems = st.number_input(
        "Number of DSA Problems Solved",
        min_value=0,
        max_value=1000,
        value=100,
        step=10
    )

    projects = st.number_input(
        "Number of Projects Completed",
        min_value=0,
        max_value=50,
        value=2,
        step=1
    )

    if st.button("Analyze My Profile", use_container_width=True):

        student = pd.DataFrame([{
            "CGPA": cgpa,
            "DSA_Problems": dsa_problems,
            "Projects": projects
        }])

        predicted_score = float(model.predict(student)[0])
        predicted_score = max(0.0, min(100.0, predicted_score))

        st.divider()
        st.header("Your Results")

        st.metric(
            label="Internship Readiness Score",
            value=f"{predicted_score:.1f}/100"
        )

        st.progress(int(round(predicted_score)))

        if predicted_score < 40:
            st.warning(
                "Your profile has several areas to strengthen. "
                "Start with consistent learning and practical work."
            )

        elif predicted_score < 60:
            st.info(
                "You're developing your profile. "
                "Consistent practice and project work can help."
            )

        elif predicted_score < 80:
            st.success(
                "Your profile is progressing well. "
                "Keep strengthening your technical skills."
            )

        else:
            st.success(
                "Your profile scores strongly under this model's "
                "readiness criteria. Keep preparing for interviews."
            )

        st.header("Your Action Plan")

        suggestions = []

        if cgpa < 7.5:
            suggestions.append(
                "**Academics:** Strengthen your understanding of core "
                "subjects and work toward improving your CGPA."
            )
        else:
            suggestions.append(
                "**Academics:** Maintain your CGPA and revise core CS subjects."
            )

        if dsa_problems < 100:
            suggestions.append(
                "**DSA:** Build consistency with arrays, strings, two "
                "pointers, sliding window, trees, and other core patterns."
            )
        elif dsa_problems < 200:
            suggestions.append(
                "**DSA:** Continue solving problems, revise older questions, "
                "and practise medium-level problems."
            )
        else:
            suggestions.append(
                "**DSA:** Focus on problem-solving quality, timed practice, "
                "and explaining your approach and complexity."
            )

        if projects < 2:
            suggestions.append(
                "**Projects:** Build at least one practical project and "
                "learn to explain its architecture and implementation."
            )
        else:
            suggestions.append(
                "**Projects:** Improve your existing projects, document "
                "technical decisions, and prepare to demonstrate them."
            )

        suggestions.append(
            "**Interview preparation:** Practise OOP, DBMS, operating "
            "systems, computer networks, and explaining your projects."
        )

        for suggestion in suggestions:
            st.markdown(f"- {suggestion}")

        st.header("Profile Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric("CGPA", f"{cgpa:.1f}/10")
        col2.metric("DSA Problems", f"{dsa_problems}")
        col3.metric("Projects", f"{projects}")

        st.caption(
            "The readiness score is an estimate produced by a model "
            "trained on synthetic examples. It does not represent your "
            "actual chance of getting shortlisted by an employer."
        )


# OTHER PAGES — TO BE BUILT

elif page == "Dashboard":

    st.title("Dashboard")
    st.write("Your internship preparation overview.")

    # Fetch database records
    dsa_df = get_dsa_problems()
    projects_df = get_projects()
    skills_df = get_skills()
    goals_df = get_daily_goals()

    internships_df = get_internships()

    total_applications = len(internships_df)

    active_applications = len(
        internships_df[
            internships_df["status"].isin(
                ["Applied", "Assessment", "Interview"]
            )
        ]
    )

    selected_applications = len(
        internships_df[
            internships_df["status"] == "Selected"
        ]
    )

    # Calculate metrics
    total_dsa = len(dsa_df)
    total_projects = len(projects_df)
    total_skills = len(skills_df)

    completed_goals = (
        int(goals_df["completed"].sum())
        if not goals_df.empty else 0
    )

    # Display metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("DSA Problems", total_dsa)
    col2.metric("Projects", total_projects)
    col3.metric("Skills", total_skills)
    col4.metric("Goals Completed", completed_goals)

    st.divider()

    st.subheader("Internship Applications")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Applications", total_applications)
    col2.metric("Active Applications", active_applications)
    col3.metric("Selected", selected_applications)

    st.divider()

    st.subheader("Recent DSA Activity")

    if not dsa_df.empty:

        recent_dsa = dsa_df.head(5)

        st.dataframe(
            recent_dsa[["problem_name", "topic", "difficulty", "date_solved"]],
            use_container_width=True,
            hide_index=True
        )
    
    else:
        st.info("No DSA problems recorded yet.")

    st.divider()

    st.subheader("Project Overview")

    if not projects_df.empty:

        st.dataframe(
            projects_df[["project_name", "technology", "status"]],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No projects added yet.")

        st.divider()

    st.subheader("Skills Overview")

    if not skills_df.empty:

        st.dataframe(
            skills_df[["skill_name", "status"]],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No skills added yet.")

        st.divider()

    st.subheader("Daily Goals")

    if not goals_df.empty:

        st.dataframe(
            goals_df[["goal", "goal_date", "completed"]],
            use_container_width=True,
            hide_index=True
        )

        total_goals = len(goals_df)
        completed = int(goals_df["completed"].sum())

        if total_goals > 0:
            progress = completed / total_goals
            st.progress(progress)
            st.caption(f"{completed} of {total_goals} goals completed")

    else:
        st.info("No daily goals added yet.")

elif page == "Progress Tracker":

    st.title("Progress Tracker")
    st.write("Track your technical learning and development.")

    st.divider()

    st.subheader("DSA Problem Tracker")

    with st.form("dsa_form"):

        problem_name = st.text_input("Problem Name")

        topic = st.selectbox(
            "Topic",
            [
                "Arrays",
                "Strings",
                "Binary Search",
                "Two Pointers",
                "Sliding Window",
                "Linked List",
                "Stack",
                "Queue",
                "Trees",
                "Graphs",
                "Dynamic Programming",
                "Heaps",
                "Greedy",
                "Backtracking",
                "Other"
            ]
        )

        difficulty = st.selectbox(
            "Difficulty",
            ["Easy", "Medium", "Hard"]
        )

        date_solved = st.date_input("Date Solved")

        submitted = st.form_submit_button(
            "Add Problem",
            use_container_width=True
        )

        if submitted:

            if problem_name.strip():

                add_dsa_problem(
                    problem_name.strip(),
                    topic,
                    difficulty,
                    str(date_solved)
                )

                st.success("DSA problem added successfully.")

            else:
                st.error("Please enter a problem name.")
            st.divider()

    st.subheader("Your Solved Problems")

    dsa_df = get_dsa_problems()

    if not dsa_df.empty:

        st.dataframe(
            dsa_df[
                ["problem_name", "topic", "difficulty", "date_solved"]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.caption(f"Total problems solved: {len(dsa_df)}")

    else:
        st.info("You haven't added any DSA problems yet.")

        st.divider()

    st.subheader("Project Tracker")

    with st.form("project_form"):

        project_name = st.text_input("Project Name")

        technology = st.text_input(
            "Technologies Used",
            placeholder="e.g. Python, Streamlit, PostgreSQL"
        )

        status = st.selectbox(
            "Project Status",
            [
                "Not Started",
                "In Progress",
                "Completed",
                "On Hold"
            ]
        )

        submitted = st.form_submit_button(
            "Add Project",
            use_container_width=True
        )

        if submitted:

            if project_name.strip():

                add_project(
                    project_name.strip(),
                    technology.strip(),
                    status
                )

                st.success("Project added successfully.")

            else:
                st.error("Please enter a project name.")

        st.divider()

    st.subheader("Your Projects")

    projects_df = get_projects()

    if not projects_df.empty:

        st.dataframe(
            projects_df[
                ["project_name", "technology", "status"]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.caption(f"Total projects tracked: {len(projects_df)}")

    else:
        st.info("You haven't added any projects yet.")

        st.divider()

    st.subheader("Skills Tracker")

    with st.form("skill_form"):

        skill_name = st.text_input("Skill Name")

        skill_status = st.selectbox(
            "Skill Status",
            [
                "Not Started",
                "Learning",
                "Practising",
                "Proficient"
            ]
        )

        submitted = st.form_submit_button(
            "Add Skill",
            use_container_width=True
        )

        if submitted:

            if skill_name.strip():

                add_skill(
                    skill_name.strip(),
                    skill_status
                )

                st.success("Skill added successfully.")

            else:
                st.error("Please enter a skill name.")

        st.divider()

    st.subheader("Your Skills")

    skills_df = get_skills()

    if not skills_df.empty:

        st.dataframe(
            skills_df[
                ["skill_name", "status"]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.caption(f"Total skills tracked: {len(skills_df)}")

    else:
        st.info("You haven't added any skills yet.")

        st.divider()

    st.subheader("Daily Goals Tracker")

    with st.form("goal_form"):

        goal = st.text_input("Daily Goal")

        goal_date = st.date_input("Goal Date")

        submitted = st.form_submit_button(
            "Add Goal",
            use_container_width=True
        )

        if submitted:

            if goal.strip():

                add_daily_goal(
                    goal.strip(),
                    str(goal_date)
                )

                st.success("Daily goal added successfully.")

            else:
                st.error("Please enter a goal.")

        st.divider()

    st.subheader("Your Daily Goals")

    goals_df = get_daily_goals()

    if not goals_df.empty:

        for _, goal_row in goals_df.iterrows():

            if int(goal_row["completed"]) == 0:

                if st.button(
                    f"Mark complete: {goal_row['goal']}",
                    key=f"complete_goal_{goal_row['id']}"
                ):

                    complete_daily_goal(int(goal_row["id"]))
                    st.rerun()

        st.dataframe(
            goals_df[
                ["goal", "goal_date", "completed"]
            ],
            use_container_width=True,
            hide_index=True
        )

        completed = int(goals_df["completed"].sum())
        total = len(goals_df)

        st.progress(completed / total)
        st.caption(f"{completed} of {total} goals completed")

    else:
        st.info("You haven't added any daily goals yet.")

elif page == "Internship Tracker":

    st.title("Internship Tracker")
    st.write("Track and manage your internship applications.")

    st.divider()

    st.subheader("Add New Application")

    with st.form("internship_form"):

        company = st.text_input("Company Name")

        role = st.text_input("Job Role")

        application_date = st.date_input("Application Date")

        status = st.selectbox(
            "Application Status",
            [
                "Applied",
                "Assessment",
                "Interview",
                "Selected",
                "Rejected"
            ]
        )

        submitted = st.form_submit_button(
            "Add Application",
            use_container_width=True
        )

        if submitted:

            if company.strip() and role.strip():

                add_internship(
                    company.strip(),
                    role.strip(),
                    str(application_date),
                    status
                )

                st.success("Application added successfully.")

            else:
                st.error("Please enter both company name and job role.")

        st.divider()

    st.subheader("Your Applications")

    internships_df = get_internships()

    if not internships_df.empty:

        st.dataframe(
            internships_df[
                ["company", "role", "application_date", "status"]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Total applications tracked: {len(internships_df)}"
        )

    else:
        st.info("You haven't added any internship applications yet.")

        st.divider()

    st.subheader("Update Application")

    internships_df = get_internships()

    if not internships_df.empty:

        selected_id = st.selectbox(
            "Select Application",
            internships_df["id"].tolist(),
            format_func=lambda x: (
                f"{internships_df.loc[internships_df['id'] == x, 'company'].iloc[0]} - "
                f"{internships_df.loc[internships_df['id'] == x, 'role'].iloc[0]}"
            )
        )

        selected = internships_df[
            internships_df["id"] == selected_id
        ].iloc[0]

        with st.form("update_internship_form"):

            new_company = st.text_input(
                "Company Name",
                value=selected["company"]
            )

            new_role = st.text_input(
                "Job Role",
                value=selected["role"]
            )

            new_date = st.date_input(
                "Application Date",
                value=pd.to_datetime(selected["application_date"]).date()
            )

            new_status = st.selectbox(
                "Application Status",
                [
                    "Applied",
                    "Assessment",
                    "Interview",
                    "Selected",
                    "Rejected"
                ],
                index=[
                    "Applied",
                    "Assessment",
                    "Interview",
                    "Selected",
                    "Rejected"
                ].index(selected["status"])
            )

            update_button = st.form_submit_button(
                "Update Application",
                use_container_width=True
            )

            if update_button:

                if new_company.strip() and new_role.strip():

                    update_internship(
                        int(selected_id),
                        new_company.strip(),
                        new_role.strip(),
                        str(new_date),
                        new_status
                    )

                    st.success("Application updated successfully.")
                    st.rerun()

                else:
                    st.error("Company name and role cannot be empty.")

    else:
        st.info("Add an application before trying to update it.")

        st.divider()

    st.subheader("Delete Application")

    internships_df = get_internships()

    if not internships_df.empty:

        delete_id = st.selectbox(
            "Select Application to Delete",
            internships_df["id"].tolist(),
            format_func=lambda x: (
                f"{internships_df.loc[internships_df['id'] == x, 'company'].iloc[0]} - "
                f"{internships_df.loc[internships_df['id'] == x, 'role'].iloc[0]}"
            ),
            key="delete_internship_select"
        )

        if st.button("Delete Application", use_container_width=True):

            delete_internship(int(delete_id))

            st.success("Application deleted successfully.")
            st.rerun()

    else:
        st.info("No applications available to delete.")

        st.divider()

    st.subheader("Application Overview")

    internships_df = get_internships()

    if not internships_df.empty:

        total = len(internships_df)
        applied = len(internships_df[internships_df["status"] == "Applied"])
        assessment = len(internships_df[internships_df["status"] == "Assessment"])
        interview = len(internships_df[internships_df["status"] == "Interview"])
        selected = len(internships_df[internships_df["status"] == "Selected"])
        rejected = len(internships_df[internships_df["status"] == "Rejected"])

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Applications", total)
        col2.metric("Assessments", assessment)
        col3.metric("Interviews", interview)

        col4, col5, col6 = st.columns(3)

        col4.metric("Applied", applied)
        col5.metric("Selected", selected)
        col6.metric("Rejected", rejected)

        st.divider()

        st.subheader("Filter Applications")

        filter_status = st.selectbox(
            "Filter by Status",
            [
                "All",
                "Applied",
                "Assessment",
                "Interview",
                "Selected",
                "Rejected"
            ]
        )

        if filter_status == "All":
            filtered_df = internships_df
        else:
            filtered_df = internships_df[
                internships_df["status"] == filter_status
            ]

        st.dataframe(
            filtered_df[
                ["company", "role", "application_date", "status"]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Add applications to see your statistics.")

elif page == "My Profile":

    st.title("My Profile")
    st.write("Manage your academic and professional information.")

    profile = get_profile()

    st.divider()

    st.subheader("Personal Information")

    with st.form("profile_form"):

        full_name = st.text_input(
            "Full Name",
            value=profile["full_name"] if profile else ""
        )

        email = st.text_input(
            "Email",
            value=profile["email"] if profile else ""
        )

        st.divider()
        st.subheader("Academic Information")

        college = st.text_input(
            "College",
            value=profile["college"] if profile else ""
        )

        degree = st.text_input(
            "Degree",
            value=profile["degree"] if profile else ""
        )

        branch = st.text_input(
            "Branch",
            value=profile["branch"] if profile else ""
        )

        graduation_year = st.number_input(
            "Graduation Year",
            min_value=2020,
            max_value=2035,
            value=int(profile["graduation_year"])
            if profile and profile["graduation_year"] else 2027
        )

        st.divider()
        st.subheader("Professional Information")

        github = st.text_input(
            "GitHub Profile URL",
            value=profile["github"] if profile else ""
        )

        linkedin = st.text_input(
            "LinkedIn Profile URL",
            value=profile["linkedin"] if profile else ""
        )

        career_goal = st.text_area(
            "Career Goal",
            value=profile["career_goal"] if profile else "",
            placeholder="Describe your career aspirations..."
        )

        submitted = st.form_submit_button(
            "Save Profile",
            use_container_width=True
        )

        if submitted:

            if full_name.strip():

                save_profile(
                    full_name.strip(),
                    college.strip(),
                    degree.strip(),
                    branch.strip(),
                    int(graduation_year),
                    email.strip(),
                    github.strip(),
                    linkedin.strip(),
                    career_goal.strip()
                )

                st.success("Profile saved successfully.")
                st.rerun()

            else:
                st.error("Please enter your full name.")

        st.divider()

    st.subheader("Profile Overview")

    profile = get_profile()

    if profile:

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Personal Details")
            st.write(f"**Name:** {profile['full_name']}")
            st.write(f"**Email:** {profile['email']}")

            st.markdown("### Academic Details")
            st.write(f"**College:** {profile['college']}")
            st.write(f"**Degree:** {profile['degree']}")
            st.write(f"**Branch:** {profile['branch']}")
            st.write(
                f"**Graduation Year:** {profile['graduation_year']}"
            )

        with col2:
            st.markdown("### Professional Details")
            st.write(f"**GitHub:** {profile['github']}")
            st.write(f"**LinkedIn:** {profile['linkedin']}")

            st.markdown("### Career Goal")
            st.write(profile['career_goal'])

    else:
        st.info("Save your profile to see your information here.")


# FOOTER

st.divider()
st.caption("CareerForge | Internship Readiness Platform")
