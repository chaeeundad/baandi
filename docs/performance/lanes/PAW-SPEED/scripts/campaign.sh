#!/bin/bash
# campaign.sh <listfile> : each line "<bin> <tag> <case> [VAR=VAL ...]"; runs sequentially via run2.sh
D=${ROOT:?}; P=$D/ps
while read -r bin tag case envs; do
  [ -z "$bin" ] && continue
  env $envs bash $P/run2.sh $P/$bin $tag $case < /dev/null
done < $1
echo "CAMPAIGN DONE $1" >> $P/campaign.log
