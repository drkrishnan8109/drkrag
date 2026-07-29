"""Utility modules for the drkrag project.

Making this directory a package so `from utils.pdf_parallel_utils import ...` resolves
both in the notebook kernel and in spawned ProcessPoolExecutor workers (which re-import
worker functions by their fully-qualified module path).
"""
