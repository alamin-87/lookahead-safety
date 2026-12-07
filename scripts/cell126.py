# notebook cell 126
import sys; sys.path.insert(0, 'code')
import section6_4_grid_gate as G

G.builders()
G.probe(my_builder, n=7, r=0.25)
G.run(my_builder)                 # the measurement
