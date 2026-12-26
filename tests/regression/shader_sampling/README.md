# Translator sampling regression

This standalone test exercises the actual SPIR-V and DXBC translators with synthetic Xenos pixel shaders. It requires no game files, graphics device, window or running emulator.

## Running on Windows x64

1. Use a Release SDK object build with Vulkan and D3D12 enabled. Compile `generate.cpp` as C++23 with the same compiler, defines, include directories and runtime library as `spirv_translator_fetch.cpp` in the rexgpu-xenos target. Omit the target's precompiled-header arguments.
2. Link this object as a console executable with the rexgpu-xenos objects for `pipeline/shader` (except the interpreter), `format/ucode`, `flags`, `registers`, `util/draw` and `DXBCChecksum`. Use the same libraries as that target, including the rexruntime import library and glslang, and linker dead-code elimination (`/OPT:REF`). Rebuild both fetch translation units from the revision under test. Avoid linking another copy of rexcore into the process.
3. Put the matching runtime DLLs on PATH. Run the executable in a clean scratch directory to produce the synthetic `.spv` and `.dxbc` files. From the repository root run `python -B tests/regression/shader_sampling/verify.py <scratch-directory>` with Python 3.10+ and assertions enabled. DXBC inspection uses the Windows system copy of d3dcompiler_47.dll.

## Coverage

The 46 cases per backend include normalized and texel coordinates, dimensionality, layer filtering, explicit and computed gradients, scale factors 3 and 2, getWeights and PCF taps at three offsets using direct and relative addressing. The checker follows operands in SPIR-V and reads DXBC assembly. Separate arithmetic checks probe minification boundaries, fractional interpolation and positive and negative layer derivatives.

A failure indicates an unexpected instruction or operand shape, or a failed arithmetic invariant. Intentional changes to equivalent shader lowering may need a corresponding update to the structural checks. This test does not run driver code or measure image quality or performance.