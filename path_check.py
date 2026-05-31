

import sys, os
print("CWD:", os.getcwd())
print("sys.path[0]:", sys.path[0])
print("Top sys.path entries:")
for p in sys.path[:5]:
    print("  ", p)

try:
    import debt_cycle
    print("Imported debt_cycle from:", debt_cycle.__file__)
except Exception as e:
    print("Import failed:", repr(e))
