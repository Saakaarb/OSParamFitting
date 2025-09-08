# Piezo Bouc-Wen Example

This example demonstrates parameter estimation for a piezoelectric actuator using the Bouc-Wen hysteresis model. The system models the dynamic behavior of a piezoelectric actuator with 6 trainable parameters.

## Problem Description

The Piezo Bouc-Wen example estimates parameters for a piezoelectric actuator model that includes:
- **6 Trainable Parameters**: alpha, beta, gamma, cp, kp, de
- **3 Integrated Variables**: xp, vp, h (position, velocity, hysteresis)
- **1 Fixed Parameter**: mp (mass)
- **Data File**: correct_units_piezo_electric_actuator.csv

## How to Run This Example

### Prerequisites

1. Ensure you have OSParamFitting installed (see main README)
2. Set up your `.env` file with `OPENAI_ENV_KEY=your_api_key`
3. Navigate to the OSParamFitting base directory

### Step 1: Create Session Structure

```bash
# Create the main sessions directory (if it doesn't exist)
mkdir -p sessions

# Create a session for the piezo fitting
cd sessions
mkdir piezo_fitting_session
cd piezo_fitting_session

# Create the inputs directory
mkdir inputs
```

### Step 2: Copy Example Files

```bash
# Copy the example XML configuration
cp ../../examples/piezo_bouc_wen/inputs/user_input.xml inputs/

# Copy the example data file
cp ../../examples/piezo_bouc_wen/inputs/correct_units_piezo_electric_actuator.csv inputs/
```

### Step 3: Run the Three-Stage Workflow

#### Stage 1: Generate Code Skeleton
```bash
python create_user_model.py piezo_fitting_session
```

#### Stage 2: Validate Your Setup
```bash
python check_user_input.py piezo_fitting_session
```

#### Stage 3: Parameter Estimation
```bash
python fit_parameters.py piezo_fitting_session
```

## Expected Results

After successful completion, you'll find in your output directory:
- `final_design_point.csv`: Best parameter values found
- `result_solution.csv`: Solution trajectory with fitted parameters  
- `pso_fitting.log`, `NODE_fitting.log`: Detailed optimization logs
- `fitting_error.txt`: Any errors encountered (if applicable)


