#!/bin/bash
# Print the R8 (LIBERO-90 living-room) cells for the given models: none and shift10 first, then swap, then shift5.
# usage: l90_cells.sh MODEL...
TASKS="46 47 48 49 50 52 53 54"
for P in none shift10 swap shift5; do for M in "$@"; do for T in $TASKS; do echo -n "$M:$P:libero_90:$T "; done; done; done
echo
