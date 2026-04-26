# T-Quartic Loss Function: A Non-Convex Gradient Approach

The **T-Quartic Loss Function** is defined by the following piecewise geometry:

$$
L(y, \hat{y}) = 
\begin{cases} 
\ln(1 + |y - \hat{y}|^4) & \text{for } |y - \hat{y}| > \tau \\
\frac{S}{k} \exp(k(|y - \hat{y}| - \tau)) + C & \text{for } |y - \hat{y}| \leq \tau
\end{cases}
$$

This repository introduces **T-Quartic**, a loss function geometry designed to solve the precision-stability trade-off in binary classification. By combining a **Logarithmic-Quartic Escarpment** for outlier robustness with a **Sharp Exponential Stage** for high-precision convergence, T-Quartic outperforms standard Binary Cross-Entropy (BCE) in noisy environments and clinical diagnostics.

---

### **Core Features**

* **Dual-Stage Gradient Geometry:** Transitions from a robust "stability stage" (handling large errors) to a high-pressure "precision stage" (handling small errors).
* **Vanishing Gradient Mitigation:** Maintains gradient pressure as the model approaches $0$ error, preventing the "stalling" common in BCE.
* **Outlier Resilience:** Uses a non-convex escarpment to dampen the influence of incorrectly labeled data and stochastic noise.

---

### **Repository Structure**

* `T-Quartic-Loss.ipynb`: The primary research notebook containing the mathematical derivation and LaTeX proofs.
* **Benchmarks:**
    * **Synthetic Stress Tests:** Evaluations on the "Moons" dataset under varying noise ($2\%$ to $10\%$) and sample sizes (up to $25k$).
    * **Clinical Data Benchmark:** A real-world application using the Wisconsin Breast Cancer dataset, demonstrating superior generalization over BCE.

---

### **Performance Highlights**

| Benchmark | T-Quartic Lead (Accuracy) | Convergence Advantage |
| :--- | :--- | :--- |
| **Synthetic (Noisy)** | **+7.30%** | Reached 85% Acc while BCE failed to converge |
| **Clinical (Breast Cancer)**| **+1.16%** | Superior generalization (98.8% Val Acc) |

---

### **Quick Start**

To implement the T-Quartic logic in your own NumPy-based training loop, use the following implementations for the loss value and its corresponding gradient:

#### **1. The Loss Function**
Used to monitor training progress and evaluate model performance.

```python
import numpy as np

def t_quartic_loss(y_true, y_pred, k=10.0, tau=0.15):
    d = np.abs(y_pred - y_true)
    
    # Handshake Constants for Continuity
    S = (4 * tau**3) / (1 + tau**4)
    C = np.log(1 + tau**4) - (S / k)
    
    # Piecewise Loss Calculation
    loss_outer = np.log(1 + d**4)
    loss_inner = (S / k) * np.exp(k * (d - tau)) + C
    
    return np.where(d > tau, loss_outer, loss_inner)
```

#### **2. The Gradient**
Used to update the model weights during training.

```python
def t_quartic_grad(y_true, y_pred, k=10.0, tau=0.15):
    error = y_pred - y_true
    d = np.abs(error)
    
    # Stability Stage (Quartic Tail)
    grad_outer = (4 * error**3) / (1 + d**4)
    
    # Precision Stage (Exponential Core)
    S = (4 * tau**3) / (1 + tau**4)
    grad_inner = S * np.exp(k * (d - tau)) * np.sign(error)
    
    return np.where(d > tau, grad_outer, grad_inner)
```
---
Author: **Aadi Kulkarni**