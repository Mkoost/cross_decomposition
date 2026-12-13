CC       = clang
CXX      = icpx
CFLAGS   = -O3 -fPIC -Wall -Wextra -std=c11
CXXFLAGS = -O3 -Wall -Wextra -std=c++17
LDFLAGS  = -shared
LDLIBS   = -lm

MKLROOT ?= /opt/intel/oneapi/mkl/latest
MKL_INC  = -I$(MKLROOT)/include
MKL_LIB  = -L$(MKLROOT)/lib/intel64 -L$(MKLROOT)/lib \
           -Wl,-rpath,$(MKLROOT)/lib/intel64 -Wl,-rpath,$(MKLROOT)/lib \
           -lmkl_rt -lpthread -ldl

LIB      := python/libcross_decomposition.so
TESTBIN  := cross_test
C_SRC    := cross_decomposition.c
C_HDR    := cross_decomposition.h
C_OBJ    := cross_decomposition.o
MAIN_SRC := main.cpp
MAIN_OBJ := main.o

all: $(LIB) $(TESTBIN)

$(C_OBJ): $(C_SRC) $(C_HDR)
	$(CC) $(CFLAGS) -c $(C_SRC) -o $@

$(LIB): $(C_OBJ)
	@mkdir -p $(dir $@)
	$(CC) $(LDFLAGS) -o $@ $(C_OBJ) $(LDLIBS)

$(MAIN_OBJ): $(MAIN_SRC) $(C_HDR)
	$(CXX) $(CXXFLAGS) $(MKL_INC) -c $(MAIN_SRC) -o $@

$(TESTBIN): $(MAIN_OBJ) $(C_OBJ)
	$(CXX) $(CXXFLAGS) -o $@ $(MAIN_OBJ) $(C_OBJ) $(MKL_LIB) $(LDLIBS)

test: $(TESTBIN)
	./$(TESTBIN)

check-py: $(LIB)
	cd python && python test_cross.py

clean:
	rm -f $(C_OBJ) $(MAIN_OBJ) $(TESTBIN) $(LIB)
	rm -rf python/__pycache__ .pytest_cache

.PHONY: all test check-py clean
.DELETE_ON_ERROR: