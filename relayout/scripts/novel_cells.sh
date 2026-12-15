#!/bin/bash
# Print the R9 (novel-object) cells for the given models: none and shift10 first, then swap, then shift5.
# usage: novel_cells.sh MODEL...
for P in none shift10 swap shift5; do for M in "$@"; do for T in 1 2 3; do echo -n "$M:$P:libero_novel:$T "; done; done; done
echo
