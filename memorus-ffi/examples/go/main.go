package main

/*
#cgo LDFLAGS: -L../../target/debug -lmemorus_ffi
#include "../../include/memorus_r.h"
#include <stdlib.h>
*/
import "C"
import (
	"fmt"
	"unsafe"
)

func main() {
	// Create a new Memorus instance with default config
	handle := C.memorus_new()
	if handle == nil {
		errMsg := C.memorus_last_error()
		if errMsg != nil {
			fmt.Printf("Failed to create Memorus: %s\n", C.GoString(errMsg))
		}
		return
	}
	defer C.memorus_free(handle)

	// Add a memory
	content := C.CString("Go can call Rust through C FFI")
	defer C.free(unsafe.Pointer(content))

	result := C.memorus_add(handle, content, nil)
	if result.error_code != C.MEMORUS_ERROR_CODE_OK {
		if result.error_message != nil {
			fmt.Printf("Add failed: %s\n", C.GoString(result.error_message))
			C.memorus_free_string(result.error_message)
		}
		return
	}
	fmt.Printf("Added memory with id: %s\n", C.GoString(result.id))
	C.memorus_free_string(result.id)

	// Count memories
	count := C.memorus_count(handle)
	fmt.Printf("Total memories: %d\n", count)

	// Search
	query := C.CString("Rust FFI")
	defer C.free(unsafe.Pointer(query))

	results := C.memorus_search(handle, query, 5, 0.0)
	if results != nil {
		fmt.Printf("Search returned %d results\n", results.count)
		C.memorus_free_search_results(results)
	}

	// Reset
	code := C.memorus_reset(handle)
	if code == C.MEMORUS_ERROR_CODE_OK {
		fmt.Println("Memory store reset successfully")
	}
}
