import CMemorus

func main() {
    // Create a new Memorus instance
    guard let handle = memorus_new() else {
        if let errPtr = memorus_last_error() {
            let msg = String(cString: errPtr)
            print("Failed to create Memorus: \(msg)")
        }
        return
    }
    defer { memorus_free(handle) }

    // Add a memory
    let content = "Swift can call Rust through C FFI"
    let result = content.withCString { ptr in
        memorus_add(handle, ptr, nil)
    }

    if result.error_code == MEMORUS_ERROR_CODE_OK {
        if let idPtr = result.id {
            let id = String(cString: idPtr)
            print("Added memory with id: \(id)")
            memorus_free_string(idPtr)
        }
    } else {
        if let errPtr = result.error_message {
            let msg = String(cString: errPtr)
            print("Add failed: \(msg)")
            memorus_free_string(errPtr)
        }
    }

    // Count
    let count = memorus_count(handle)
    print("Total memories: \(count)")

    // Search
    let searchResults = "Rust FFI".withCString { ptr in
        memorus_search(handle, ptr, 5, 0.0)
    }
    if let sr = searchResults {
        print("Search returned \(sr.pointee.count) results")
        memorus_free_search_results(sr)
    }

    // Reset
    let code = memorus_reset(handle)
    if code == MEMORUS_ERROR_CODE_OK {
        print("Memory store reset successfully")
    }
}

main()
