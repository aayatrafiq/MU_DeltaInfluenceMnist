
# MNIST Delta-Influence Machine Unlearning

This project implements and evaluates **Delta-Influence Unlearning** on a Multi-Layer Perceptron (MLP) trained on the MNIST dataset. The goal is to "unlearn" specific digit classes (0-9) from a trained model while preserving accuracy on the remaining (retain) data.

## Project Structure
- `mnist_delta_influence_unlearn.py`: Core implementation of the Delta-Influence algorithm.
- `evaluation.py`: Script to iterate through all 10 digits and evaluate the unlearning effectiveness.
- `verify_forgetting.py`: Detailed diagnostic script comparing Unlearned models against Retrain (ground truth) and Base models using accuracy, entropy, and Membership Inference Attacks (MIA).

## Methodology
The unlearning process follows three steps:
1.  **Fisher Information Computation**: Approximates the inverse Hessian by averaging squared gradients over the retain set.
2.  **Forget-Set Gradient Calculation**: Computes the gradient of the loss on the specific class to be unlearned.
3.  **Newton Step**: Performs a scaled gradient ascent update on the model parameters:
    `θ_new = θ_old + α * F⁻¹ * ∇Loss_forget`

## Summary of Findings
We evaluated the performance of this unlearning method across all 10 digits. The metrics demonstrate a clear tradeoff between effective forgetting and model stability.

| Class | Base Retain | Base Forget | Post Retain | Post Forget |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 96.70 | 98.88 | 96.33 | 0.00 |
| 1 | 96.65 | 98.94 | 94.50 | 0.00 |
| 2 | 96.83 | 97.58 | 95.14 | 0.00 |
| 3 | 96.75 | 98.32 | 94.38 | 0.00 |
| 4 | 97.62 | 90.43 | 13.10 | 0.00 |
| 5 | 96.96 | 96.41 | 65.39 | 0.00 |
| 6 | 96.70 | 98.85 | 95.99 | 81.11 |
| 7 | 96.75 | 98.35 | 95.13 | 42.70 |
| 8 | 97.11 | 95.07 | 77.23 | 0.00 |
| 9 | 97.03 | 95.84 | 67.40 | 0.00 |

### Key Observations
1.  **Effective Forgetting**: For 8 out of 10 digits, the Post Forget accuracy is 0.00%, confirming that the method is highly effective at erasing specific target knowledge.
2.  **Stability Issues**: Classes 4, 5, 8, and 9 exhibit significant "Post Retain" accuracy drops, suggesting that the unlearning update is too aggressive for these classes, leading to catastrophic forgetting of general knowledge.
3.  **Resistance**: Classes 6 and 7 proved difficult to unlearn, with high residual accuracy, indicating these classes are more deeply encoded or require a more precise unlearning step.

## Recommendations
- **Adaptive Hyperparameters**: Implement class-specific `ALPHA` (learning rate) values to avoid collateral damage on "sensitive" classes (e.g., 4, 5, 8, 9).
- **Reproducibility**: Use a fixed random seed (`torch.manual_seed`) across all experiments to ensure consistent baseline performance.
