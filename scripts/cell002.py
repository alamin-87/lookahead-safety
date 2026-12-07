# notebook cell 2
import importlib, runner, e1_chain
importlib.reload(runner); importlib.reload(e1_chain)
from runner import Runner
import e1_chain as E
import numpy as np

# a single measurement, to check the import worked
E.measure(H=12, r=0.0, k=2, T=200, eta=1e-3)
