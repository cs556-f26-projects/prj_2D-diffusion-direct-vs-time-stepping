# make           build sweep
# make results   rerun the time-step sweep for all four solvers (each one takes 5-30 min on one core)
# make figures   redraw the plots (Python with numpy and matplotlib)
#
# Needs MSYS2 ucrt64 with g++, eigen3 and amgcl.
# figures/equation.png and figures/matrix_3x5.png are LaTeX renders and are not regenerated.

UCRT64 ?= C:/msys64/ucrt64
CXXFLAGS = -std=c++17 -O3 -march=native -Wall -I$(UCRT64)/include/eigen3

sweep: sweep.cpp problem.h
	g++ $(CXXFLAGS) -o sweep sweep.cpp

results: sweep
	./sweep cholesky 96 408
	./sweep gs 96 408
	./sweep cg 96 408
	./sweep amg 96 408

figures:
	python eigs.py
	python plot_condition.py
	python plot_sweep.py

clean:
	rm -f sweep sweep.exe

.PHONY: results figures clean
