"""The simulator and SAC in JAX, so training runs on the GPU from end to end.

The NumPy/numba simulator in `sdc.sim` stays the reference: this one is checked against it
(tests/test_jax.py), and policies trained here are evaluated there.
"""
