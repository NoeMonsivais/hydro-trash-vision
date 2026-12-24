"""Block C: physically calibrated mass estimation.

Measurement chain:

    mask -> angular area -> projected area (needs range) -> mass

Every step carries an explicit uncertainty, and every step can be
replaced by its reference value to measure how many grams of error it
contributes (see ``budget.py``).
"""
