from matplotlib import pyplot as plt
import numpy as np

def plot_result(design_point: np.ndarray, label: str="default"):
    plt.plot(design_point)
    plt.show()

if __name__ == "__main__":
    
    # load pso_fitting and NODE_fitting log files
    # need to remove title line
    pso_fitting = np.loadtxt("pso_fitting.log", delimiter=",")
    NODE_fitting = np.loadtxt("NODE_fitting.log", delimiter=",")
    
    plot_list_x=list(pso_fitting[:,0])+list(max(pso_fitting[:,0])+NODE_fitting[:,0])
    plot_list_y=list(pso_fitting[:,1])+list(NODE_fitting[:,1])

    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"

    # plot pso_fitting and NODE_fitting
    plt.plot(plot_list_x,plot_list_y, label="PSO")
    plt.plot(max(pso_fitting[:,0])+NODE_fitting[:,0],NODE_fitting[:,1], label="NODE")
    plt.grid()
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.legend()
    plt.legend()
    plt.savefig("robertson_loss_plot.png")
    plt.close()

    # plot the results with dual y-axes

    result = np.loadtxt("result_solution.csv", delimiter=",")

    # Create figure and first axis
    fig, ax1 = plt.subplots()
    
    # Left y-axis: y2 (lines 50-51)
    ax1.plot(result[:,0], result[:,2], label="$y_{2}$ (true)", linewidth=4, color='blue')
    ax1.plot(result[:,0], result[:,5], label="$y_{2}$ (model)", color='lightblue')
    ax1.set_xscale("log")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("$y_{2}$ Concentration", color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid()
    
    # Create second y-axis
    ax2 = ax1.twinx()
    
    # Right y-axis: y1 and y3 (lines 37-41)
    ax2.plot(result[:,0], result[:,1], label="$y_{1}$ (true)", linewidth=4, color='red')
    ax2.plot(result[:,0], result[:,4], label="$y_{1}$ (model)", color='pink')
    ax2.plot(result[:,0], result[:,3], label="$y_{3}$ (true)", linewidth=4,color='darkred')
    ax2.plot(result[:,0], result[:,6], label="$y_{3}$ (model)", color='lightcoral')
    ax2.set_ylabel("$y_{1}$, $y_{3}$ Concentration", color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    
    # Combine legends and place above the plot
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    
    # Create legend above the plot with more space
    fig.legend(lines1 + lines2, labels1 + labels2, 
               loc='upper center', bbox_to_anchor=(0.5, 1.02), 
               ncol=3, frameon=True, fancybox=True, shadow=True)
    
    # Adjust layout to make room for legend - more space at top
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)  # More space for legend above
    
    plt.savefig("result_robertson_combined.png", dpi=300, bbox_inches='tight')
    plt.close()

    