#ifndef TSPC_SUPPORT_ASAN_MLIR_ABI_H
#define TSPC_SUPPORT_ASAN_MLIR_ABI_H

/* Prebuilt libLLVM/libMLIR archives compiled without ASan
 * (LLVM_ADDRESS_SANITIZER_BUILD=0), so BumpPtrAllocator::Allocate() inside
 * libMLIR*.a never unpoisons slabs. When tspc TUs compile with -fsanitize=address,
 * include <sanitizer/asan_interface.h> first and neutralize only the inline LLVM
 * header macro pair (__asan_poison_memory_region / __asan_unpoison_memory_region)
 * so BumpPtrAllocator ABI matches libMLIR*.a while ASan runtime user-poisoning
 * (allow_user_poisoning=1) stays active without any __asan_default_options override.
 */
#if defined(__SANITIZE_ADDRESS__)
#define TSPC_ASAN_ACTIVE_ 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TSPC_ASAN_ACTIVE_ 1
#endif
#endif

#if defined(TSPC_ASAN_ACTIVE_) && !defined(TSPC_INSTRUMENTED_LLVM_LIBS)
#if defined(__has_include)
#if __has_include(<sanitizer/asan_interface.h>)
#include <sanitizer/asan_interface.h>
#endif
#endif
#undef __asan_poison_memory_region
#undef __asan_unpoison_memory_region
#define __asan_poison_memory_region(p, size) ((void)(p), (void)(size))
#define __asan_unpoison_memory_region(p, size) ((void)(p), (void)(size))
#endif

#undef TSPC_ASAN_ACTIVE_

#endif
