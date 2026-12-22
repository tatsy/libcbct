# AGENTS.md

## Overview

- This project is a C++ library for cone-beam CT reconstruction
- It will also provide a Python interface for the library

## Rule

- Without specific permission, do not edit the code in this repository
- Write code comments in English.
- Write commit comments also in English.

## C++

- This project uses C++20.
- Define library-owned C++ classes, functions, types, and constants in `libcbct` namespace.
- Use `libcbct::detail` for implementation details needed in headers and anonymous namespaces for helpers local to a `.cpp` file.
- Keep namespace aliases and using directives out of public headers. Applications may use a local alias such as `namespace cbct = libcbct;`.
- Qualify library references inside macros so that they work from a consumer's namespace.
- Keep `main`, external ABI entry points, and third-party declarations in their required scopes. Shader entry-point names are independent of C++ namespaces.
- Use the existing `kPi` family of APIs for mathematical constants; keep `<numbers>` usage inside `Common/Constants.h`.
- Logging and assertions are namespaced functions using compile-time checked format strings and `std::source_location` for caller diagnostics.
- Assertion arguments are evaluated even when `LIBCBCT_DISABLE_ASSERT` disables checking. Keep side effects out of assertion arguments.

## Device support

- This project will support only Vulkan backend.
- CPU implementation is maintained as reference.
- CUDA implementation will be removed.
