# notebook cell 101
P,U,pi = grid_r(7,0.25,0.30)
print('actions per state:', P.shape[1])
print('with |A|=2, "boost the j safest" has only j=1, so the two-level gate')
print('IS the optimal mechanism — the agreement is an identity, not evidence.')
