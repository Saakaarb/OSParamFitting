# Van der Pol Session Example

This example demonstrates parameter estimation for the Van der Pol oscillator using OSParamFitting. The Van der Pol oscillator is a classical nonlinear oscillator that exhibits limit cycle behavior.

## Problem Description

The Van der Pol session example estimates parameters for a nonlinear oscillator model that includes:
- **1 Trainable Parameter**: mu (damping parameter)
- **2 Integrated Variables**: x1, x2 (position and velocity)
- **Data File**: vanderpol_data.csv

## How to Run This Example

### Prerequisites

1. Ensure you have OSParamFitting installed (see main README)
2. Set up your `.env` file with `OPENAI_ENV_KEY=your_api_key`
3. Navigate to the OSParamFitting base directory

### Step 1: Create Session Structure

```bash
# Create the main sessions directory (if it doesn't exist)
mkdir -p sessions

# Create a session for the Van der Pol oscillator
cd sessions
mkdir vanderpol_session
cd vanderpol_session

# Create the inputs directory
mkdir inputs
```

### Step 2: Copy Example Files

```bash
# Copy the example XML configuration
cp ../../examples/vanderpol_session/inputs/user_input.xml inputs/

# Copy the example data file
cp ../../examples/vanderpol_session/inputs/vanderpol_data.csv inputs/
```

### Step 3: Run the Three-Stage Workflow

#### Stage 1: Generate Code Skeleton
```bash
python create_user_model.py vanderpol_session
```

#### Stage 2: Validate Your Setup
```bash
python check_user_input.py vanderpol_session
```

#### Stage 3: Parameter Estimation
```bash
python fit_parameters.py vanderpol_session
```

## Expected Results

After successful completion, you'll find in your output directory:
- `final_design_point.csv`: Best parameter values found
- `result_solution.csv`: Solution trajectory with fitted parameters  
- `pso_fitting.log`, `NODE_fitting.log`: Detailed optimization logs
- `fitting_error.txt`: Any errors encountered (if applicable)


