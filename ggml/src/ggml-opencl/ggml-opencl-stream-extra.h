#pragma once
#include "ggml.h"
#include <algorithm>
#include <vector>
#include <unordered_set>

template<class T>
inline void ggml_opencl_stream_replace_extra(T * stable, T * fresh,
                                            std::vector<T *> & in_use,
                                            std::vector<T *> & available) {
    // Transfer ownership of every field, including standalone scale buffers.
    // The temporary extra must be cleared before it is returned to the pool.
    GGML_ASSERT(stable && fresh && stable != fresh);
    auto it = std::find(in_use.begin(), in_use.end(), fresh);
    GGML_ASSERT(it != in_use.end());
    stable->reset();
    *stable = *fresh;
    *fresh = T{};
    in_use.erase(it);
    available.push_back(fresh);
}

// The tensor header can be copied or rebound. The layout belongs to the extra
// stored in the buffer context; views inherit it from their allocation owner.
inline bool ggml_opencl_soa_has_extra(const std::unordered_set<const void *> & extras,
                                     const ggml_tensor * tensor) {
    if (!tensor) return false;
    const ggml_tensor * key = tensor->view_src ? tensor->view_src : tensor;
    return key->extra && extras.count(key->extra) != 0;
}
