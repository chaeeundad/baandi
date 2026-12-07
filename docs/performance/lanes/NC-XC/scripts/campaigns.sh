#!/bin/bash
cd /home/work/test/baandi-claude-main/ncxc-lane
NCXC_PROBE=time bash run.sh /home/work/test/baandi-claude-main/ncxc-lane/bin-probe time-np1 mgo81 cu11 cu1us1 si641
NCXC_PROBE=time bash run.sh /home/work/test/baandi-claude-main/ncxc-lane/bin-probe time-np8 h2o8 mgo88 cu18 cu1us8 si648
NCXC_PROBE=full bash run.sh /home/work/test/baandi-claude-main/ncxc-lane/bin-probe full-np1 h2o1 mgo81 cu11 cu1us1 si641
echo CAMP1 DONE >> /home/work/test/baandi-claude-main/ncxc-lane/camp.log
#!/bin/bash
cd /home/work/test/baandi-claude-main/ncxc-lane
for r in 1 2 3; do
  for arm in direct polarized; do
    BAANDI_NC_XC_UNPOLARIZED_C=$arm bash run.sh /home/work/test/baandi-claude-main/ncxc-lane/bin-impl ab-$arm-r$r h2o1 mgo81 cu11 cu1us1 si641 h2o8 mgo88 cu18 cu1us8 si648
  done
done
echo CAMP2 DONE >> /home/work/test/baandi-claude-main/ncxc-lane/camp.log
