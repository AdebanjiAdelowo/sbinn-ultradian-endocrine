import sys, numpy as np
sys.path.insert(0, sys.argv[2])
from sbinn_ultradian.model import simulate, MEAL_T_ALL, MEAL_Q_ALL, MEAL_T_TRAIN, MEAL_Q_TRAIN
ref = np.loadtxt(sys.argv[1]); t = ref[:, 0]; yr = ref[:, 1:]
ours = simulate(t, meal_t=MEAL_T_ALL, meal_q=MEAL_Q_ALL).x
rel = np.abs(ours - yr).max(0) / np.abs(yr).max(0)
print("max |ours-ref| / max|ref| per state (0-2999 min):", np.array2string(rel, precision=2))
ours_tr = simulate(t[:1800]).x  # training data generated with 3 meals only
print("training window, 3-meal vs ref 4-meal data:", np.abs(ours_tr - yr[:1800]).max())
print("ref G at t=0,1799:", yr[0, 2], yr[1799, 2], " ref x(1799):", np.round(yr[1799], 4))
