# make        -> compila build/libppm_estatico.so (o ppm.py tambem compila sozinho)
# make test   -> roda os testes
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fPIC

build/libppm_estatico.so: src/ppm_estatico/ppm_capi.cpp src/ppm_estatico/StaticPPM.hpp ppm-c/src/PPMModel.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -shared -I ppm-c/src -o $@ src/ppm_estatico/ppm_capi.cpp

test: build/libppm_estatico.so
	python3 -m pytest -q

clean:
	rm -rf build

.PHONY: test clean
