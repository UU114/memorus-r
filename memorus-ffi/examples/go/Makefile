.PHONY: build run clean

LIB_DIR = ../../target/debug
INCLUDE_DIR = ../../include

build:
	cargo build -p memorus-ffi --quiet
	CGO_LDFLAGS="-L$(LIB_DIR)" CGO_CFLAGS="-I$(INCLUDE_DIR)" go build -o memorus_example .

run: build
	LD_LIBRARY_PATH=$(LIB_DIR) ./memorus_example

clean:
	rm -f memorus_example
