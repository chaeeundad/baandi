mpirun -np 4 --map-by pe-list=36\,37\,38\,39:ordered --bind-to core --report-bindings /home/mino/fq/builds/orig-mpi-dfti/bin/pw.x -nk 1 -nd 1 -in /scr/mino/rustdft/codex-c5-nio-24dd1516/qe.in 
