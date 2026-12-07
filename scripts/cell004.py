# notebook cell 4
irr = df[df.r == 0.0]
print(f"in window: {irr.in_window.sum()}/{len(irr)}")
irr[['k','T','eta','lnS','thm3_lo','thm3_hi','in_window']].sort_values(['k','T'])
