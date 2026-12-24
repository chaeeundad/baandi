#!/bin/bash
cd ~/baandi-validation/work/claude-main-relaxwarm-b6df0274
./cli_cases.sh $PWD/bin/dft-cli-final final uspp-si-ions-off paw-si-ions-off uspp-si-cell-off paw-si-cell-off nc-si-ions-default nc-si-cell-default uspp-si-ions-on paw-si-ions-on uspp-si-cell-on paw-si-cell-on
for c in uspp-si-ions-off paw-si-ions-off uspp-si-cell-off paw-si-cell-off nc-si-ions-default; do python3 -I compare.py identity cli/baseline/$c/out/results.json cli/final/$c/out/results.json; done
python3 -I compare.py identity cli/baseline2/nc-si-cell-default/out/results.json cli/final/nc-si-cell-default/out/results.json
for c in uspp-si-ions uspp-si-cell paw-si-ions paw-si-cell; do python3 -I compare.py onoff cli/final/$c-off/out/results.json cli/final/$c-on/out/results.json; done
echo G1 DONE
