# Contributing to TDA-NET

Thank you for your interest in contributing to TDA-NET! This document provides guidelines for reporting issues, submitting contributions, and collaborating on research.

## Code of Conduct

We are committed to providing a welcoming and inclusive environment for all contributors. Please treat all participants with respect and professionalism.

## Reporting Issues

If you encounter a bug, have a feature request, or spot an error in the documentation:

1. **Check existing issues** to avoid duplicates
2. **Provide clear details**:
   - Python version and environment (output of `python --version`)
   - Steps to reproduce the issue
   - Expected vs. actual behavior
   - Relevant error messages or logs

3. **For reproducibility**: Include a minimal code snippet that demonstrates the problem

## Making Changes

### Development Setup

1. Fork the repository and clone locally:
   ```bash
   git clone https://github.com/your-username/tda-net.git
   cd tda-net
   ```

2. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Code Style

- Follow PEP 8 conventions
- Use meaningful variable names aligned with mathematical notation in docstrings
- Include docstrings for all functions (NumPy style)
- Add inline comments for non-obvious algorithmic steps
- Limit lines to 88 characters where practical

### Testing and Validation

- Ensure all existing experiments run without error
- If modifying core algorithms, verify against known test cases
- For changes to persistent homology computation: validate Betti numbers against theoretical formulas
- Document any performance changes in commit messages

### Commits and Pull Requests

- Write clear, descriptive commit messages
- Reference issue numbers when applicable (e.g., "Fixes #42")
- Keep commits focused on a single logical change
- In pull requests:
  - Explain the motivation and approach
  - Reference related issues or papers
  - Provide before/after comparisons if relevant
  - Test locally before submission

## Research Contributions

If you are publishing research using or extending TDA-NET:

1. **Cite the original work**: Include proper attribution to Stevens et al. (2026)
2. **Extend responsibly**: If modifying the persistent homology computation or grid generation, validate against existing benchmarks
3. **Share results**: Consider submitting a paper or technical note linking back to this repository
4. **Contribute improvements**: Bug fixes and performance optimizations are always welcome

## Areas for Contribution

Priority areas include:

- **Efficiency**: Optimize persistent homology computation for larger grids
- **Visualization**: Additional analysis plots or interactive dashboards
- **Grid types**: Extensions to other topologies (small-world, scale-free, lattices beyond hexagonal)
- **Power systems**: Integration with real grid data (IEEE test cases, MATPOWER)
- **Documentation**: Expanded tutorials, mathematical derivations, or case studies
- **Testing**: Comprehensive unit tests and integration tests

## License

By contributing to TDA-NET, you agree that your contributions will be licensed under the MIT License, consistent with the project's existing license.

## Questions?

Feel free to open a discussion issue or contact the maintainers at contact@chaosdriven.tech.

---

Thank you for advancing the science of network resilience!
