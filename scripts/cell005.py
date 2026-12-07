# notebook cell 5
d = E.distances(*E.build_chain(12, 0.0)[:2], 13, 2)
print('distances:', d[:13])
print('gated at k=3:', [s for s in range(13) if 0 < d[s] <= 3])

P, U, pi = E.build_chain(12, 0.0)
s_gated = 10                                   # d = 2, inside the gated region
P[s_gated, E.HOLD] = P[s_gated, E.ADVANCE]     # now every action descends
try:
    E.check_hold_action(P, U, 13, 2, k=3)
    print('FAIL: (A1) guard silent')
except ValueError as e:
    print('ok  (A1) guard:', e)

# and confirm the guard passes on the untouched chain
P2, U2, _ = E.build_chain(12, 0.0)
print('clean chain passes:', E.check_hold_action(P2, U2, 13, 2, k=3))
