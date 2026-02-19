#!/usr/bin/env python3
"""
Example demonstrating the mathematical tools available to the math_nerd agent.
This script showcases symbolic mathematics, numerical computation, and visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from sympy import symbols, diff, integrate, sin, cos, exp, limit, oo, pprint, simplify

def demonstrate_calculus():
    """Demonstrate symbolic calculus operations."""
    print("=== Symbolic Calculus with SymPy ===\n")
    
    # Define symbolic variables
    x = symbols('x')
    
    # Example function
    f = x**3 - 2*x**2 + x - 5
    print("Function: f(x) = ", f)
    
    # Derivative
    f_prime = diff(f, x)
    print("Derivative: f'(x) = ", f_prime)
    
    # Integral
    f_integral = integrate(f, x)
    print("Integral: ∫f(x)dx = ", f_integral)
    
    # Definite integral
    definite = integrate(f, (x, 0, 2))
    print("Definite integral from 0 to 2:", definite)
    
    # Limit
    limit_val = limit(sin(x)/x, x, 0)
    print("\nLimit of sin(x)/x as x->0:", limit_val)
    print()

def demonstrate_linear_algebra():
    """Demonstrate linear algebra operations."""
    print("=== Linear Algebra with NumPy ===\n")
    
    # Create a matrix
    A = np.array([[1, 2], [3, 4]])
    print("Matrix A:")
    print(A)
    
    # Determinant
    det_A = np.linalg.det(A)
    print(f"\nDeterminant: {det_A}")
    
    # Eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(A)
    print(f"\nEigenvalues: {eigenvalues}")
    print("Eigenvectors:")
    print(eigenvectors)
    print()

def demonstrate_visualization():
    """Demonstrate mathematical visualization."""
    print("=== Mathematical Visualization ===\n")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Simple function
    x = np.linspace(-5, 5, 100)
    y = x**2 - 2*x + 1
    axes[0, 0].plot(x, y, 'b-', linewidth=2)
    axes[0, 0].grid(True)
    axes[0, 0].set_title('Quadratic Function: f(x) = x² - 2x + 1')
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('f(x)')
    
    # Plot 2: Trigonometric functions
    x = np.linspace(0, 2*np.pi, 100)
    axes[0, 1].plot(x, np.sin(x), 'r-', label='sin(x)', linewidth=2)
    axes[0, 1].plot(x, np.cos(x), 'b-', label='cos(x)', linewidth=2)
    axes[0, 1].grid(True)
    axes[0, 1].legend()
    axes[0, 1].set_title('Trigonometric Functions')
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel('y')
    
    # Plot 3: Exponential and logarithm
    x = np.linspace(0.1, 3, 100)
    axes[1, 0].plot(x, np.exp(x), 'g-', label='e^x', linewidth=2)
    axes[1, 0].plot(x, np.log(x), 'm-', label='ln(x)', linewidth=2)
    axes[1, 0].grid(True)
    axes[1, 0].legend()
    axes[1, 0].set_title('Exponential and Logarithm')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('y')
    
    # Plot 4: 3D visualization (using contour)
    x = np.linspace(-3, 3, 100)
    y = np.linspace(-3, 3, 100)
    X, Y = np.meshgrid(x, y)
    Z = X**2 + Y**2
    contour = axes[1, 1].contourf(X, Y, Z, levels=20, cmap='viridis')
    axes[1, 1].set_title('Contour Plot: f(x,y) = x² + y²')
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel('y')
    plt.colorbar(contour, ax=axes[1, 1])
    
    plt.tight_layout()
    plt.savefig('examples/math_tools_demo.png', dpi=150, bbox_inches='tight')
    print("Visualization saved to examples/math_tools_demo.png")
    print()

if __name__ == "__main__":
    print("Math Nerd Agent - Tool Demonstration")
    print("=" * 50 + "\n")
    
    demonstrate_calculus()
    demonstrate_linear_algebra()
    demonstrate_visualization()
    
    print("=" * 50)
    print("Demo complete! The math_nerd agent has access to:")
    print("- SymPy for symbolic mathematics")
    print("- NumPy for numerical computation")
    print("- Matplotlib for visualization")
    print("- And many more tools for mathematical problem solving!")
