# libnmpc_<nom>.so = code acados généré + observateur CasADi + nmpc_core.c
# make NOM=c25 ACADOS=/chemin/acados   (installation locale d'acados ; par défaut ../_acados)
NOM ?= c25
ACADOS ?= ../_acados
B = build/$(NOM)
G = $(B)/c_generated_code
SRC = $(filter-out $(G)/main_%,$(wildcard $(G)/*.c)) $(wildcard $(G)/*_model/*.c) $(wildcard $(G)/*_cost/*.c) $(B)/F_obs.c nmpc_core.c
CFLAGS ?= -O2 -fPIC
INC = -I$(B) -I$(G) -I$(ACADOS)/include -I$(ACADOS)/include/acados -I$(ACADOS)/include/blasfeo/include -I$(ACADOS)/include/hpipm/include -I$(ACADOS)
LIB = -L$(ACADOS)/lib -Wl,-rpath,$(abspath $(ACADOS)/lib) -lacados -lhpipm -lblasfeo -lm

$(B)/libnmpc.so: $(SRC) $(B)/solveur.h
	$(CC) $(CFLAGS) -shared $(INC) -o $@ $(SRC) $(LIB)
