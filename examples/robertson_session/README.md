# Robertson Session Example

This example demonstrates parameter estimation for the classical Robertson chemical kinetics system using OSParamFitting. The Robertson system is a well-known stiff ODE system that tests the robustness of numerical methods.

## Problem Description

The Robertson session example estimates parameters for a chemical kinetics model that includes:
- **3 Trainable Parameters**: k1, k2, k3 (reaction rate constants)
- **3 Integrated Variables**: y1, y2, y3 (species concentrations)
- **1 Fixed Parameter**: unused_constant
- **Data File**: robertson_data.csv

## How to Run This Example

### Prerequisites

1. Ensure you have OSParamFitting installed (see main README)
2. Set up your `.env` file with `OPENAI_ENV_KEY=your_api_key`
3. Navigate to the OSParamFitting base directory

### Step 1: Create Session Structure

```bash
# Create the main sessions directory (if it doesn't exist)
mkdir -p sessions

# Create a session for the Robertson system
cd sessions
mkdir robertson_session
cd robertson_session

# Create the inputs directory
mkdir inputs
```

### Step 2: Copy Example Files

```bash
# Copy the example XML configuration
cp ../../examples/robertson_session/inputs/user_input.xml inputs/

# Copy the example data file
cp ../../examples/robertson_session/inputs/robertson_data.csv inputs/
```

### Step 3: Run the Three-Stage Workflow

#### Stage 1: Generate Code Skeleton
```bash
python create_user_model.py robertson_session
```

#### Stage 2: Validate Your Setup
```bash
python check_user_input.py robertson_session
```

#### Stage 3: Parameter Estimation
```bash
python fit_parameters.py robertson_session
```

## Expected Results

After successful completion, you'll find in your output directory:
- `final_design_point.csv`: Best parameter values found
- `result_solution.csv`: Solution trajectory with fitted parameters  
- `pso_fitting.log`, `NODE_fitting.log`: Detailed optimization logs
- `fitting_error.txt`: Any errors encountered (if applicable)


