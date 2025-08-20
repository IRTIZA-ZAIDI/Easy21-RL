import numpy as np
import matplotlib.pyplot as plt
from easy21.environment import Easy21
from easy21.mc_control import MonteCarloControl
from easy21.sarsa_lambda import SarsaLambda
from easy21.linear_approx import LinearSarsaLambda
from easy21.utils import plot_value_function, create_results_directory


def run_experiments():
    create_results_directory()
    env = Easy21()

    # 1. Monte Carlo Control
    print("Running Monte Carlo Control...")
    mc = MonteCarloControl(env)
    mc.train(num_episodes=100000)
    V_star = mc.get_value_function()
    plot_value_function(
        V_star, "Optimal Value Function V*", "easy21_results/mc_value_function.png"
    )

    # Save the true Q values for comparison
    true_Q = mc.Q.copy()

    # 2. TD Learning with different lambda values
    print("Running Sarsa(λ) with different lambda values...")
    lambda_values = np.arange(0, 1.1, 0.1)
    mse_final = []
    mse_histories = {}

    for lam in lambda_values:
        sarsa = SarsaLambda(env)
        mse_history = sarsa.train(lam, num_episodes=1000, true_Q=true_Q)
        if mse_history is not None:
            mse_final.append(mse_history[-1])
            mse_histories[lam] = mse_history

    # Plot MSE vs Lambda
    plt.figure(figsize=(12, 8))
    plt.plot(lambda_values, mse_final, "o-", linewidth=2, markersize=8)
    plt.xlabel("λ", fontsize=14)
    plt.ylabel("Mean Squared Error", fontsize=14)
    plt.title("MSE vs λ for Sarsa(λ)", fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.savefig("easy21_results/sarsa_lambda_mse.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Plot learning curves for ALL lambda values
    plt.figure(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(lambda_values)))

    for i, lam in enumerate(lambda_values):
        if lam in mse_histories:
            plt.plot(
                mse_histories[lam], label=f"λ={lam:.1f}", color=colors[i], alpha=0.8
            )

    plt.xlabel("Episode", fontsize=14)
    plt.ylabel("Mean Squared Error", fontsize=14)
    plt.title("Learning Curves for Sarsa(λ) - All λ Values", fontsize=16)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        "easy21_results/sarsa_all_lambda_learning_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Also plot just λ=0 and λ=1 for comparison with the original assignment
    plt.figure(figsize=(10, 6))
    if 0 in mse_histories:
        plt.plot(mse_histories[0], label="λ=0 (TD)", linewidth=2)
    if 1 in mse_histories:
        plt.plot(mse_histories[1], label="λ=1 (MC)", linewidth=2)
    plt.xlabel("Episode", fontsize=14)
    plt.ylabel("Mean Squared Error", fontsize=14)
    plt.title("Learning Curves: TD(0) vs Monte Carlo", fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(
        "easy21_results/sarsa_td_vs_mc_learning_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # 3. Linear Function Approximation
    print("Running Linear Sarsa(λ) with different lambda values...")
    lin_mse_final = []
    lin_mse_histories = {}

    for lam in lambda_values:
        lin_sarsa = LinearSarsaLambda(env)
        mse_history = lin_sarsa.train(lam, num_episodes=1000, true_Q=true_Q)
        if mse_history is not None:
            lin_mse_final.append(mse_history[-1])
            lin_mse_histories[lam] = mse_history

    # Plot MSE vs Lambda for linear approximation
    plt.figure(figsize=(12, 8))
    plt.plot(lambda_values, lin_mse_final, "o-", linewidth=2, markersize=8)
    plt.xlabel("λ", fontsize=14)
    plt.ylabel("Mean Squared Error", fontsize=14)
    plt.title("MSE vs λ for Linear Sarsa(λ)", fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.savefig(
        "easy21_results/linear_sarsa_lambda_mse.png", dpi=300, bbox_inches="tight"
    )
    plt.close()

    # Plot learning curves for ALL lambda values (linear approximation)
    plt.figure(figsize=(12, 8))
    colors = plt.cm.plasma(np.linspace(0, 1, len(lambda_values)))

    for i, lam in enumerate(lambda_values):
        if lam in lin_mse_histories:
            plt.plot(
                lin_mse_histories[lam], label=f"λ={lam:.1f}", color=colors[i], alpha=0.8
            )

    plt.xlabel("Episode", fontsize=14)
    plt.ylabel("Mean Squared Error", fontsize=14)
    plt.title("Learning Curves for Linear Sarsa(λ) - All λ Values", fontsize=16)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        "easy21_results/linear_sarsa_all_lambda_learning_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Also plot just λ=0 and λ=1 for linear approximation
    plt.figure(figsize=(10, 6))
    if 0 in lin_mse_histories:
        plt.plot(lin_mse_histories[0], label="λ=0 (TD)", linewidth=2)
    if 1 in lin_mse_histories:
        plt.plot(lin_mse_histories[1], label="λ=1 (MC)", linewidth=2)
    plt.xlabel("Episode", fontsize=14)
    plt.ylabel("Mean Squared Error", fontsize=14)
    plt.title("Learning Curves: Linear TD(0) vs Linear MC", fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(
        "easy21_results/linear_sarsa_td_vs_mc_learning_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # 4. Generate discussion points
    with open("easy21_results/discussion.txt", "w") as f:
        f.write("Discussion of Results:\n\n")
        f.write("1. Pros and cons of bootstrapping in Easy21:\n")
        f.write(
            "   - Pros: Bootstrapping can lead to faster learning as it updates estimates based on other estimates\n"
        )
        f.write(
            "   - Cons: It can introduce bias and may not converge to the true value function in some cases\n\n"
        )

        f.write(
            "2. Would you expect bootstrapping to help more in blackjack or Easy21? Why?\n"
        )
        f.write(
            "   - Bootstrapping would likely help more in blackjack because it has a larger state space\n"
        )
        f.write(
            "   - Easy21 has a relatively small state space, so Monte Carlo methods can work well\n\n"
        )

        f.write("3. Pros and cons of function approximation in Easy21:\n")
        f.write(
            "   - Pros: It can generalize across states and handle continuous state spaces\n"
        )
        f.write(
            "   - Cons: It may not capture the exact optimal policy and can be more computationally expensive\n\n"
        )

        f.write(
            "4. How would you modify the function approximator to get better results?\n"
        )
        f.write("   - Use more features with finer granularity\n")
        f.write(
            "   - Try different types of features (e.g., tile coding, radial basis functions)\n"
        )
        f.write(
            "   - Experiment with different step sizes and exploration strategies\n\n"
        )

        f.write("5. Observations from all lambda curves:\n")
        f.write(
            "   - Lower λ values (more bootstrapping) typically learn faster but may converge to biased solutions\n"
        )
        f.write(
            "   - Higher λ values (less bootstrapping) learn slower but may achieve lower final error\n"
        )
        f.write(
            "   - The optimal λ depends on the specific problem and the trade-off between speed and accuracy\n"
        )


if __name__ == "__main__":
    run_experiments()
