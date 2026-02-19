# Math Nerd Agent Tools Configuration

## Overview
This document explains the tools configured for the **math_nerd** agent, designed to assist with Math 1710 coursework and general mathematical problem-solving.

## Required Tools

### 1. **bash** - Command Execution
- **Purpose**: Execute Python scripts and install mathematical libraries
- **Use Cases**:
  - Run computational scripts with SymPy, NumPy, SciPy
  - Execute mathematical programs
  - Install required packages via pip
  - Run tests and validate solutions

### 2. **create** - File Creation
- **Purpose**: Create new mathematical documents and code files
- **Use Cases**:
  - Generate LaTeX documents for formal mathematical writeups
  - Create Python scripts for computations
  - Build solution files for problem sets
  - Generate Jupyter notebooks

### 3. **edit** - File Modification
- **Purpose**: Modify existing files
- **Use Cases**:
  - Update mathematical solutions
  - Refine LaTeX documents
  - Debug computational code
  - Improve mathematical explanations

### 4. **view** - File Reading
- **Purpose**: Read existing files and directories
- **Use Cases**:
  - Review previous solutions
  - Read mathematical notes
  - Examine problem statements
  - Inspect LaTeX documents

### 5. **grep** - Content Search
- **Purpose**: Search through files for specific content
- **Use Cases**:
  - Find specific mathematical formulas
  - Locate related problems
  - Search for theorems or definitions
  - Find similar solution approaches

### 6. **glob** - File Pattern Matching
- **Purpose**: Find files by name patterns
- **Use Cases**:
  - Locate problem sets
  - Find related mathematical documents
  - Organize solution files
  - Batch process multiple files

## Python Libraries (via bash)

### Symbolic Mathematics
- **sympy**: Symbolic calculus, algebra, equation solving
  - Derivatives, integrals, limits, series
  - Equation solving (algebraic, differential)
  - Matrix operations symbolically
  - Simplification and factoring

### Numerical Computation
- **numpy**: Numerical operations and linear algebra
  - Matrix operations and linear algebra
  - Array computations
  - Numerical methods
  - Statistical functions

- **scipy**: Advanced mathematical functions
  - Optimization algorithms
  - Numerical integration
  - ODE/PDE solvers
  - Special functions

### Visualization
- **matplotlib**: Mathematical plotting and visualization
  - 2D function plots
  - 3D surface plots
  - Contour plots
  - Multiple subplots

### Data Analysis
- **pandas**: Data manipulation and analysis
  - Statistical analysis
  - Data organization
  - CSV/Excel handling
  - Time series analysis

## Agent Capabilities

### Problem Solving
1. **Calculus**: Derivatives, integrals, limits, series, multivariable calculus
2. **Linear Algebra**: Matrix operations, eigenvalues, vector spaces, transformations
3. **Differential Equations**: ODEs, PDEs, systems of equations, analytical and numerical solutions
4. **Discrete Mathematics**: Combinatorics, graph theory, logic, proofs
5. **Statistics**: Distributions, hypothesis testing, regression, probability

### Documentation
- LaTeX formatted equations and proofs
- Step-by-step solution explanations
- Mathematical writeups following academic standards
- Clear presentation of mathematical reasoning

### Verification
- Symbolic verification of analytical solutions
- Numerical validation of approximations
- Multiple solution methods for cross-checking
- Error analysis and bounds

## Example Workflow

### Solving a Calculus Problem
```python
from sympy import symbols, diff, integrate, simplify

# Define the problem
x = symbols('x')
f = x**3 - 2*x**2 + x - 5

# Find derivative
f_prime = diff(f, x)

# Find integral
f_integral = integrate(f, x)

# Evaluate definite integral
result = integrate(f, (x, 0, 2))
```

### Creating Visualizations
```python
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-5, 5, 1000)
y = np.sin(x) / x

plt.plot(x, y)
plt.title('sinc function')
plt.savefig('solution.png')
```

## Best Practices

1. **Show All Work**: Always provide step-by-step solutions for educational value
2. **Verify Results**: Cross-check answers using both symbolic and numerical methods
3. **Use Visualizations**: Include graphs when they enhance understanding
4. **Format with LaTeX**: Present mathematical expressions clearly
5. **Explain Reasoning**: Don't just compute - explain the mathematical thinking
6. **Check Edge Cases**: Consider special cases and boundary conditions

## Demo

See `examples/math_tools_demo.py` for a comprehensive demonstration of all tools in action, which generates visualizations showing:
- Quadratic functions
- Trigonometric functions
- Exponential and logarithmic functions
- Multivariable contour plots

## Conclusion

The **math_nerd** agent is equipped with professional-grade mathematical tools suitable for:
- University-level mathematics coursework (including Math 1710)
- Research-level mathematical computation
- Publication-quality mathematical documentation
- Educational support with clear explanations

All tools work together to provide a complete mathematical problem-solving environment.
