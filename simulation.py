# emergent_econ_sim_annotated.py

import numpy as np             # For numerical computations (arrays, random numbers, etc.)
import matplotlib.pyplot as plt  # For plotting graphs

# -------------------------------
# 1Environment
# -------------------------------
class LaborMarketEnv:
    """
    This class simulates a simple labor market environment:
    - n_agents: number of agents (workers)
    - n_tasks: number of tasks in the market
    - k_tuple: how many skills are needed for each task
    - fairness: whether a fairness constraint is applied
    """
    def __init__(self, n_agents=5, n_tasks=5, k_tuple=2, fairness=True):
        self.n_agents = n_agents
        self.n_tasks = n_tasks
        self.k_tuple = k_tuple
        self.fairness = fairness
        self.reset()  # Initialize agent skills and task requirements

    def reset(self):
        """
        Initialize agent skills and task requirements:
        - agent_skills: a matrix of shape (agents x tasks), initially all zeros
        - task_requirements: which skills each task requires (a k-tuple of skills)
        """
        # All agents start with zero skills
        self.agent_skills = np.zeros((self.n_agents, self.n_tasks))

        # Each task randomly requires k_tuple of skills
        self.task_requirements = np.zeros((self.n_tasks, self.n_tasks))
        for t in range(self.n_tasks):
            skills = np.random.choice(self.n_tasks, self.k_tuple, replace=False)
            self.task_requirements[t, skills] = 1

        return self.agent_skills.copy()  # Return initial skills


# -------------------------------
# 2️Simple Skill Emergence Simulation
# -------------------------------
def simple_skill_emergence(env, episodes=500, skill_increment=0.05):
    """
    Simulate agents learning skills over time.
    - env: LaborMarketEnv object
    - episodes: number of iterations
    - skill_increment: how much skill increases per episode
    Returns:
    - list of average competence at each episode
    """
    k_tuple_competence = []  # Store average competence over episodes
    agent_skills = env.reset()  # Initialize agent skills

    for ep in range(episodes):
        # --- Each agent randomly improves one skill per episode ---
        for i in range(env.n_agents):
            skill_to_improve = np.random.randint(0, env.n_tasks)
            # Add skill_increment, capped at 1.0
            agent_skills[i, skill_to_improve] = min(1.0, agent_skills[i, skill_to_improve] + skill_increment)

        # --- Compute competence for all agents ---
        competence = 0
        for i in range(env.n_agents):
            # Check which tasks each agent fully qualifies for (all required skills >=1)
            matches = np.all(agent_skills[i] >= env.task_requirements, axis=1)
            # Fraction of tasks agent qualifies for
            competence += np.sum(matches) / env.n_tasks
        competence /= env.n_agents  # Average over all agents

        # --- Apply fairness penalty if required ---
        if env.fairness:
            # Penalize high skill disparity among agents
            penalty = np.mean(np.std(agent_skills, axis=0))
            competence -= penalty * 0.1  # scale the penalty

        # Ensure competence is non-negative
        k_tuple_competence.append(max(0, competence))

    return k_tuple_competence


# -------------------------------
# 3Run Experiments & Plot
# -------------------------------
def run_experiments():
    episodes = 500

    # Create environments with and without fairness
    env_fair = LaborMarketEnv(fairness=True)
    env_unfair = LaborMarketEnv(fairness=False)

    # Run simulation
    competence_fair = simple_skill_emergence(env_fair, episodes)
    competence_unfair = simple_skill_emergence(env_unfair, episodes)

    # --- Plot results ---
    plt.figure(figsize=(10,6))
    plt.plot(competence_fair, label="With Fairness", color='orange')
    plt.plot(competence_unfair, label="No Fairness", color='blue')
    plt.xlabel("Episode")
    plt.ylabel("Average k-tuple Competence")
    plt.title("Emergence of Economic Skills: Fairness vs No Fairness")
    plt.legend()
    plt.grid(True)
    plt.show()

    # --- Print summary metrics ---
    avg_no_fair = np.mean(competence_unfair)
    avg_fair = np.mean(competence_fair)
    fairness_penalty = avg_no_fair - avg_fair

    print(f"Average Competence (No Fairness): {avg_no_fair:.3f}")
    print(f"Average Competence (With Fairness): {avg_fair:.3f}")
    print(f"Competence Loss due to Fairness Constraint: {fairness_penalty:.3f}")


# -------------------------------
# 4️Main
# -------------------------------
if __name__ == "__main__":
    run_experiments()
