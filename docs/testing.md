# Testing OpenTSP

Start with the [toolchain setup](installation.md). The [architecture validation chapter](../opentsp-arch-spec/docs/validation.md) defines the modeled obligations and their oracles. Run checks from the source directory with its packages installed. Use the same executable, profile, weights, host input, and seed when reproducing a result.

| Tier | Commands | Evidence |
|---|---|---|
| Source and build | `just lint`, `just check-docs`, `just check-freeze` | Formatting, compiler lints, test wiring, documentation and specification source consistency. The gates work in a source directory without Git metadata. |
| Workspace | `just test` | Rust integration tests, the replay feature, performance-model formulas and formal infrastructure controls. It needs the native reference toolchain for tests that use the C emulator. |
| Assembler and simulator parity | `just asm-diff`, `just iss-diff`, `just iss-vectors`, `just harness-contract` | Independent assembler outputs and refusal codes, model/ISS diagnostic order, simulated cycles, traces and data for the selected profiles and programs. |
| Program journeys | `just e2e`, `just programs` | Complete paths from assembly and weight packing through both simulators and native ISS execution where its input supports the case. |
| Compiler | `just compiler-fast` in the compiler Python environment, `just compiler-qualify WORK TOOLCHAIN` with the native build dependencies | Admission and failure controls, followed by CTest and the installed contract suite. See the [compiler guide](../opentsp-compiler/README.md) for the supported build environment. |
| Tang compiler | `just compiler-tang` in the compiler environment, optionally with `TANG_CORE` set to the Verilator core executable | Compile one-layer ONNX graphs, check adverse controls, run both entry lists on the ISS and compare the cache layouts. |
| FPGA prototype program | `just fpga-program` | The whole TinyStories program of the [`tang138k` prototype](fpga-prototype.md) on one simulated chip, with random weights, bit for bit against an independent NumPy model. It covers the program and the profile, not RTL. |
| FPGA prototype RTL | `just fpga-rtl` | Verilator checks arithmetic against `tsp-numerics`, event generators, all four address-loop levels, stalled stream reuse, asynchronous FIFOs, JTAG byte framing, randomized and corner programs, stage-end SRAM and cycle counts, serial prompts, and memory and transport faults. See the [board guide](fpga-prototype-board.md) for vendor timing and hardware checks. |
| Browser playground | `cargo test --release -p tsp-iss-web`, `just web-test`, `just web-page-test`, `just web-story-test` | The simulator compiled to WebAssembly against the native tools on every program case, the drawn values against the stored ones, the page in a browser, and its whole-model example against the numerical reference. They need Node.js and the Rust target `wasm32-unknown-unknown`; the page test also needs Playwright. |
| Tang binary in the browser | `just web-tang-test` with the [pinned input files](../opentsp-web/README.md#reproduce-the-tests) | Compare TSPC image bytes, all non-boot launch counters, IDs and the KV digest against the board example. Exercise the browser with a second prompt and damaged files. |
| Website | `just site-test` | The homepage run against the simulator, the [FPGA case study](../opentsp-site/README.md#ai-native-fpga-case-study) against recorded board counters and IDs, links and both pages in Chromium at several widths. It needs what the playground tests need, with Playwright. |
| Reference and component proof | `just model-test`, `just model-prove`, `just verify-all`, `just ras-prove` | Model-linked vectors and directed checks, SMT, exhaustive decode, Lean and refinement checks within their stated domains. Lean and management RTL proofs have their own installation requirements. |
| Serving | `just vllm-surface`, `just vllm-unit`, `just vllm-binding-test`, `just showcase-test`, `just vllm-serve-test` | Pinned vLLM API, model runner, Rust binding and real engine on both simulated backends. These require the serving environment. Some cases require locally cached checkpoints or cold package generation. |
| GPT-2 and fault recovery | `just vllm-ship-e2e`, `just ras-qualify`, `just gpt2-demo` | The small fixture exercises scheduling, resident KV and numerical parity. The browser runs the full four-chip model from the [sealed deployment bundle](demos.md#gpt-2-setup). Building the bundle requires the upstream checkpoint. The recovery campaign exercises result fencing and starts both real models. Set `OPENTSP_SHIP_PACKAGE` when the bundle is outside its default location. See [serving-domain validation](../opentsp-arch-spec/docs/validation.md#serving-domain-ras-verification). |
| Extended campaigns | `just prove-nightly`, `just model-coverage`, `just model-transcendental` | Mutation sensitivity, profile sweeps, proof and test reach, and large numerical campaigns. Requirements and runtimes depend on the campaign and host. |

For a behavioral change, start with the smallest assertion that would fail for the old behavior. Derive the expected result from the specification, a distinct oracle, or a preserved known result. A negative control should expose the actual failure. Advance to an external entry point when the change affects wiring, configuration, build artifacts, or shutdown.

Keep the reference, candidate, and test data identities with a failure. Use a fixed seed for reproduction and record the variants exercised. Compare actual outputs and statuses. A matching timeout, missing backend, or empty test selection does not establish equivalence. A selected suite qualifies only the checks it lists. General serving tests report skips when an upstream checkpoint required for comparison is missing. Run the dedicated suites to qualify each full model from its deployment bundle.

For the real-model recovery campaign, after preparing both demos:

```bash
OPENTSP_SHIP_PACKAGE="${OPENTSP_GPT2_4_PROGRAMS:-$HOME/.cache/opentsp/gpt2-four-chip}" just ras-qualify
```

Set `OPENTSP_SHOWCASE` and `OPENTSP_GPT2` for non-default TinyStories and GPT-2 test paths. Keep the sealed-package override local to this command. The two-layer GPT-2 test fixtures use their own generated cache.

The worker and device tests use controlled failures to exercise error reporting and cleanup. Serving qualification also runs the actual engine and simulated chips. Cross-implementation comparison can catch divergent execution but inherits errors shared by the specification and its generated data. The separate numerical oracle and component proofs address specific parts of that risk. The [assurance limitations](assurance.md) define the remaining whole-machine and hardware scope.

## Tang prototype checks

<a href="https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html"><img src="../opentsp-compiler/tspc/docs/tang/tang-mega-138k-pro.jpg" alt="Sipeed Tang Mega 138K Pro Dock with its FPGA module and two DDR3 packages" width="380"></a>

**Sipeed Tang Mega 138K Pro Dock** · GW5AST-LV138FPG676AC1/I0 · 138,240 LUT4s · 340 block RAMs · 298 DSP units · 1 GB DDR3. The measured two-superlane processor runs at 50 MHz with 192 KiB of on-chip SRAM.

[Sipeed board specifications](https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html) · [Pro schematics](https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic) · [Gowin GW5AST data sheet](https://cdn.gowinsemi.com.cn/DS1239E.pdf) · [Photo by Sipeed, MIT](../opentsp-compiler/tspc/docs/tang/LICENSE.sipeed.txt)

The tests above can run without a board. To qualify a hardware build, first [compare instruction results and stage state](../opentsp-compiler/tspc/docs/guide/README.md#5-compare-the-iss-and-rtl) and [delay the last input](fpga-prototype.md#reproduce-the-stalled-receive). Then match the [routed reports](fpga-prototype.md#synthesis-placement-and-routing) to the bitstream, confirm the actual device revision and use the [board procedure](fpga-prototype-board.md). Record the program identity, clocks, IDs and mutable KV region separately.
